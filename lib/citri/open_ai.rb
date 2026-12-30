require 'json'
require 'uri'
require 'securerandom'
require_relative 'cancelled'
require_relative 'semaphore'

module Citri
  # An OpenAI-compatible Rack application for engines that include it. This
  # module handles routing, JSON, the fields every engine treats alike, SSE
  # framing and timings. The engine provides:
  #
  #   model_id, context_size   the reported model ID and context capacity
  #   properties               engine fields of GET /props
  #   default_seed             the seed of requests without one (nil: random)
  #   max_output_tokens        the output cap of requests without one (nil: none)
  #   prepare(request)         render and tokenize, raising ArgumentError for a
  #                            bad request; returns an object with prompt_tokens
  #   complete(prepared, request, limit, timings) { |field, value| }
  #                            generate, yielding :content, :reasoning_content
  #                            or :tool_calls; returns the finish reason (first,
  #                            if an array, as for citri 0.1)
  #   parallel                 how many complete may run at a time, on threads of
  #                            their own; the others wait (default 1)
  #   prompt_cache             optionally, its PromptCache, for the slot actions
  #   continues_messages?      whether prepare can leave the last assistant message
  #                            open, for continue_final_message (default false)
  #   render(request), tokenize(text, special:, parse:), detokenize(ids)
  #                            optionally, for llama-server's /apply-template,
  #                            /tokenize and /detokenize
  #   close
  #
  # complete reports the prompt and each token through timings. Output buffers
  # text for it.
  module OpenAI
    KEEPALIVE_SECONDS = 1
    SAMPLE_FIELDS = %w[temperature reasoning_temperature top_k top_p min_p presence_penalty repetition_penalty].freeze
    RANDOM_SEED = 0xffffffff # llama.cpp's, also written as -1

    # The fields of a completion request that have an effect here or in an engine.
    REQUEST_FIELDS = (SAMPLE_FIELDS + %w[
      model messages prompt tools tool_choice chat_template_kwargs reasoning_effort continue_final_message add_generation_prompt
      thinking_budget_tokens repeat_penalty seed stop max_tokens max_completion_tokens n_predict cache_prompt prompt_cache_key
      stream stream_options timings_per_token return_progress]).freeze
    # Labels, the choice of a slot (there is one), and extra diagnostics. They cannot change an answer.
    INERT_FIELDS = %w[user metadata store service_tier safety_identifier id_slot verbose response_fields sse_ping_interval reasoning_control].freeze
    # They promise the form of the answer. A client would take anything else for that form, so these are refused.
    PROMISES = {'grammar' => [''], 'json_schema' => [], 'response_format' => [{'type' => 'text'}]}.freeze
    # Other settings are ignored with a line in the log, so that a newer client still gets its answer.
    # These values leave them off anyway.
    OFF_VALUES = {
      'n' => [1], 'logprobs' => [false], 'top_logprobs' => [0], 'n_probs' => [0], 'logit_bias' => [{}, []], 'echo' => [false],
      'suffix' => [''], 'parallel_tool_calls' => [true], 'frequency_penalty' => [0], 'reasoning_format' => %w[auto deepseek]
    }.freeze
    TEXT_TOOLS = {'/apply-template' => :render, '/tokenize' => :tokenize, '/detokenize' => :detokenize}.freeze
    ROUTES = [*%w[/v1 /props /slots /health /tools], *TEXT_TOOLS.keys].freeze

    @told = {}

    # What a request asks for and does not get exactly. One line in the log for each, not one per request.
    def self.note_once(text)
      return if @told[text]
      @told[text] = true
      warn "citri: #{text}"
    end

    # Reported as llama-server does, so that clients can shorten the chat.
    # An answer that could not be finished, with a message for whoever reads the chat.
    AnswerFailed = Class.new(StandardError)

    class ContextOverflow < ArgumentError
      attr_reader :fields

      def initialize(tokens, size)
        @fields = {code: 400, type: 'exceed_context_size_error', n_prompt_tokens: tokens, n_ctx: size}
        super("request (#{tokens} tokens) exceeds the available context size (#{size} tokens), try increasing it")
      end
    end

    # A completion request after the checks common to every engine. sampling
    # holds the request's sampling fields as symbols. cache_key is deprecated:
    # the prompt cache goes by the prompt alone.
    Request = Struct.new(:chat, :data, :sampling, :seed, :stops, :reuse, :cache_key, keyword_init: true)

    class Timings
      attr_reader :predicted_n
      # Called with llama.cpp's prompt_progress fields during prefill.
      attr_accessor :on_progress

      def start_prompt(fresh, cached)
        @prompt_n, @cache_n = fresh, cached
        @predicted_n = 0
        @start = clock
        @excluded_prompt = @excluded_decode = 0.0
        @processed = cached
        report_progress
      end

      def advance_prompt(n)
        @processed += n
        report_progress
      end

      def finish_prompt
        @decode_start = clock
        @processed = @cache_n + @prompt_n
        report_progress
      end

      # Runs the block, whose time counts as neither prefill nor decode: an
      # engine's work that is neither, such as moving weights in and out
      # of GPU memory.
      def excluded
        started = clock
        yield
      ensure
        elapsed = clock - started
        if @decode_start
          @excluded_decode += elapsed
        else
          @excluded_prompt += elapsed
        end
      end

      private def report_progress
        @on_progress&.call(total: @cache_n + @prompt_n, cache: @cache_n, processed: @processed,
                           time_ms: (clock - @start - @excluded_prompt).round)
      end

      def record_token
        @predicted_n += 1
        @last_token = clock
      end

      # Speculative decoding: tokens drafted and accepted, as llama-server
      # reports them (draft_n, draft_n_accepted) when it drafts.
      def record_drafts(drafted, accepted)
        @draft_n = (@draft_n || 0) + drafted
        @draft_n_accepted = (@draft_n_accepted || 0) + accepted
      end

      def to_h
        prompt_ms = @prompt_n.positive? ? @decode_start - @start - @excluded_prompt : 0.0
        steps = [@predicted_n - 1, 0].max
        decode_ms = steps.positive? ? @last_token - @decode_start - @excluded_decode : 0.0
        {cache_n: @cache_n, prompt_n: @prompt_n, prompt_ms: prompt_ms,
         prompt_per_token_ms: @prompt_n.positive? ? prompt_ms / @prompt_n : 0.0,
         prompt_per_second: prompt_ms.positive? ? 1000 * @prompt_n / prompt_ms : 0.0,
         predicted_n: @predicted_n, predicted_ms: decode_ms,
         predicted_per_token_ms: steps.positive? ? decode_ms / steps : 0.0,
         predicted_per_second: decode_ms.positive? ? 1000 * steps / decode_ms : 0.0}
          .merge(@draft_n&.positive? ? {draft_n: @draft_n, draft_n_accepted: @draft_n_accepted} : {})
      end

      private def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
    end

    # Token pieces can split a UTF-8 character or a requested stop sequence.
    # Hold the unfinished suffix until the next token or end of generation.
    class Output
      def initialize(stops, &emit)
        @stops, @emit = stops, emit
        @decoder = Encoding::Converter.new('UTF-8', 'UTF-16LE', invalid: :replace, undef: :replace)
        @pending = +''
      end

      def write(bytes)
        @pending << @decoder.convert(bytes).encode('UTF-8')
        if (at = @stops.filter_map { |s| @pending.index(s) }.min)
          @emit.call(@pending[0,at]) if at.positive?
          return false
        end
        keep = @stops.map do |s|
          [s.size-1, @pending.size].min.downto(1).find { |n| @pending.end_with?(s[0,n]) } || 0
        end.max || 0
        n = @pending.size - keep
        @emit.call(@pending.slice!(0,n)) if n.positive?
        true
      end

      def finish
        @pending << @decoder.finish.encode('UTF-8')
        @emit.call(@pending) unless @pending.empty?
      end
    end

    # Calls observer.call(event, fields) for each completion, on the request's
    # thread, perhaps during its turn, so observers must be quick. They only
    # observe: the return value is ignored, and an observer that raises is
    # logged and skipped. Events, with the request's id in fields:
    #   :start    prompt_tokens:, limit:
    #   :progress processed:, total: while the prompt fills; field: (:content,
    #             :reasoning_content or :tool_calls) for each piece of output
    #   :finish   finish: (the finish reason, 'error' or 'disconnect'), usage:
    #             (nil unless it finished), timings: (Timings#to_h, nil if it
    #             failed before the prompt), error: (the exception's class name)
    def observe(&observer)
      (@observers ||= []) << observer
      self
    end

    # Ends the streams with this error at once, for a server that has to stop.
    # Without it a client could take the end of the connection for the end of the answer.
    def stop_answers(message)
      CREATE.synchronize { streams.values }.each { |stop| stop.call(message) }
    end

    def parallel = 1
    def continues_messages? = false

    # The directory of saved sessions (--slot-save-path), or nil.
    attr_accessor :slot_save_path

    # Whether a session file name is one llama-server would accept: no
    # directories, control or reserved characters, or names the file system
    # would change.
    def self.valid_filename?(name)
      return false unless name.is_a?(String) && !name.empty? && name.bytesize <= 255
      name = name.dup.force_encoding(Encoding::UTF_8)
      return false unless name.valid_encoding?
      forbidden = '/\\:*?"<>|'.codepoints + [0xFF0E, 0x2215, 0x2216, 0xFFFD, 0xFEFF]
      return false if name.each_codepoint.any? { |c| c <= 0x1F || c.between?(0x7F, 0x9F) || forbidden.include?(c) }
      !(name.start_with?(' ') || name.end_with?(' ', '.') || name.include?('..'))
    end

    def call(env)
      @openai_created ||= Time.now.to_i
      route = env['PATH_INFO'].to_s
      method = env['REQUEST_METHOD']
      model = {id: model_id, object: 'model', created: @openai_created, owned_by: 'citri'}
      result = case route
               when '/health' then {status: 'ok'}
               when '/props' then {role: 'model', model_alias: model_id, total_slots: slots.size}.merge(properties)
               when '/tools' then []
               when '/slots' then slots
               when %r{\A/slots/([^/]+)\z} then return slot_action($1, env, method)
               when '/v1/models' then {object: 'list', data: [model]}
               when "/v1/models/#{model_id}" then model
               when '/v1/chat/completions', '/v1/completions', '/v1/chat/completions/input_tokens', *TEXT_TOOLS.keys
                 return openai_error(404, 'Unknown endpoint') if TEXT_TOOLS[route] && !respond_to?(TEXT_TOOLS[route])
                 return openai_error(405, 'Use POST') unless method == 'POST'
                 return openai_error(415, 'Expected application/json') unless env['CONTENT_TYPE'].to_s.split(';').first == 'application/json'
                 data = JSON.parse(env['rack.input'].read.to_s)
                 raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
                 # The server has one model, so any model name selects it, as in
                 # llama-server; many clients send a fixed name.
                 return completion(data, route == '/v1/chat/completions') if %w[/v1/chat/completions /v1/completions].include?(route)
                 return [200, {'content-type' => 'application/json'}, [JSON.generate(text_tool(route, data))]]
               else return openai_error(404, 'Unknown endpoint')
               end
      return openai_error(405, 'Use GET') unless %w[GET HEAD].include?(method)
      [200, {'content-type' => 'application/json'}, [JSON.generate(result)]]
    rescue JSON::ParserError
      openai_error(400, 'Invalid JSON')
    rescue ContextOverflow => e
      [400, {'content-type' => 'application/json'}, [JSON.generate(error: {message: e.message, **e.fields})]]
    rescue ArgumentError => e
      openai_error(400, e.message)
    rescue StandardError => e
      warn "citri: #{e.full_message}"
      openai_error(500, e.is_a?(AnswerFailed) ? e.message : 'Inference failed')
    end

    private

    CREATE = Mutex.new
    private_constant :CREATE
    # The requests that run.
    def running = @running || CREATE.synchronize { @running ||= Semaphore.new(parallel) }

    # How to end each stream that is open.
    def streams = @streams ||= {}.compare_by_identity

    # The one slot, for saving, whatever parallel is.
    def slots = [{id: 0, is_processing: running.busy?, n_ctx: context_size}]

    # llama-server's slot actions: save writes the live session to a file of
    # the session directory, and restore makes a saved one the live session.
    # Both wait until no request runs, so that the live one is complete.
    def slot_action(id, env, method)
      return openai_error(405, 'Use POST') unless method == 'POST'
      unless slot_save_path
        return openai_error(501, 'This server does not support slots action. Start it with `--slot-save-path`')
      end
      cache = prompt_cache if respond_to?(:prompt_cache)
      return openai_error(501, 'This engine cannot save sessions') unless cache.respond_to?(:fingerprint)
      return openai_error(400, 'Invalid slot ID') unless id == '0'
      action = URI.decode_www_form(env['QUERY_STRING'].to_s).to_h['action']
      return openai_error(400, 'Invalid action') unless %w[save restore].include?(action)
      data = JSON.parse(env['rack.input'].read.to_s)
      filename = data.is_a?(Hash) && data['filename']
      return openai_error(400, 'Invalid filename') unless OpenAI.valid_filename?(filename)
      path = File.join(slot_save_path, filename)
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
      tokens, bytes = running.synchronize(running.places) do
        action == 'save' ? cache.save_session(path) : cache.restore_session(path)
      end
      ms = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond) - started
      result = if action == 'save'
                 {id_slot: 0, filename: filename, n_saved: tokens, n_written: bytes, timings: {save_ms: ms}}
               else
                 {id_slot: 0, filename: filename, n_restored: tokens, n_read: bytes, timings: {restore_ms: ms}}
               end
      [200, {'content-type' => 'application/json'}, [JSON.generate(result)]]
    rescue ArgumentError, SystemCallError => e
      openai_error(400, "Unable to #{action} slot: #{e.message}")
    end

    def openai_error(status, message, code = nil)
      [status, {'content-type' => 'application/json'},
       [JSON.generate(error: {message: message, type: status == 500 ? 'server_error' : 'invalid_request_error', code: code})]]
    end

    # llama-server's helpers around a prompt. Clients measure a chat with them
    # to know when to shorten it.
    def text_tool(route, data)
      case route
      when '/tokenize'
        text = data['content']
        raise ArgumentError, 'expected text content' unless text.is_a?(String)
        OpenAI.note_once('with_pieces is not supported and ignored') if data['with_pieces']
        special = data.fetch('add_special', false)
        {tokens: text.empty? && !special ? [] : tokenize(text, special: special, parse: data.fetch('parse_special', true))}
      when '/detokenize'
        ids = data['tokens']
        raise ArgumentError, 'expected an array of token ids' unless ids.is_a?(Array) && ids.all? { |id| id.is_a?(Integer) && id >= 0 }
        {content: detokenize(ids)}
      else
        check_continuation(data)
        request = Request.new(chat: true, data: data, sampling: {}, stops: [])
        return {prompt: render(request)} if route == '/apply-template'
        {input_tokens: prepare(request).prompt_tokens, object: 'response.input_tokens'}
      end
    end

    def check_continuation(data)
      resume = data['continue_final_message']
      raise ArgumentError, 'continue_final_message must be boolean' unless [true, false, nil].include?(resume)
      raise ArgumentError, 'cannot set both add_generation_prompt and continue_final_message' if resume && data['add_generation_prompt']
      return if continues_messages? || !resume && data['add_generation_prompt'] != false
      raise ArgumentError, 'continuing a partial assistant message is unsupported'
    end

    def check_fields(data)
      data.each do |name, value|
        next if REQUEST_FIELDS.include?(name) || INERT_FIELDS.include?(name) || OFF_VALUES[name]&.include?(value) || PROMISES[name]&.include?(value)
        raise ArgumentError, "#{name} is unsupported, an answer cannot be held to a given form" if PROMISES.key?(name)
        OpenAI.note_once("#{name.inspect} is not supported and ignored")
      end
    end

    def completion(data, chat)
      data = data.compact # null means unset
      check_fields(data)
      check_continuation(data)
      stream = data.fetch('stream',false)
      raise ArgumentError, 'stream must be boolean' unless [true,false].include?(stream)
      live_timings = data.fetch('timings_per_token', false)
      raise ArgumentError, 'timings_per_token must be boolean' unless [true,false].include?(live_timings)
      progress = data.fetch('return_progress', false)
      raise ArgumentError, 'return_progress must be boolean' unless [true,false].include?(progress)
      options = data.slice(*SAMPLE_FIELDS).transform_keys(&:to_sym)
      options[:repetition_penalty] ||= data['repeat_penalty'] if data.key?('repeat_penalty')
      raise ArgumentError, 'sampling parameters must be numeric' unless options.values.all? { |v| v.is_a?(Numeric) }
      options[:top_k] = options[:top_k].to_i if options.key?(:top_k)
      # Without --seed or a seed in the request, each request samples with its own.
      seed = data.fetch('seed') { default_seed || RANDOM_SEED }
      raise ArgumentError, 'seed must be an integer' unless seed.is_a?(Integer)
      seed = SecureRandom.random_number(1 << 31) if seed & RANDOM_SEED == RANDOM_SEED
      stops = data['stop'] || []
      stops = [stops] if stops.is_a?(String)
      raise ArgumentError, 'stop expects strings' unless stops.is_a?(Array) && stops.all?(String)
      stops = stops.reject(&:empty?)
      stream_options = data.fetch('stream_options', {})
      raise ArgumentError, 'expected an object for stream_options' unless stream_options.is_a?(Hash)
      cache_key = data['prompt_cache_key']
      raise ArgumentError, 'prompt_cache_key must be a string' unless cache_key.nil? || cache_key.is_a?(String)
      reuse = data.fetch('cache_prompt',true)
      raise ArgumentError, 'cache_prompt must be boolean' unless [true,false].include?(reuse)
      request = Request.new(chat: chat, data: data, sampling: options, seed: seed, stops: stops, reuse: reuse, cache_key: cache_key)

      prepared = prepare(request)
      prompt_tokens = prepared.prompt_tokens
      room = context_size - prompt_tokens
      raise ContextOverflow.new(prompt_tokens, context_size) unless room.positive?
      pre_encode = data['n_predict'] == 0 && !data.key?('max_tokens') && !data.key?('max_completion_tokens')
      limit = data.fetch('max_completion_tokens') { data.fetch('max_tokens') { data.fetch('n_predict', max_output_tokens || room) } }
      limit = room if limit == -1
      raise ArgumentError, 'expected a positive integer token limit' unless pre_encode || (limit.is_a?(Integer) && limit.positive?)
      limit = [room, limit].min

      base = {id: "#{chat ? 'chatcmpl' : 'cmpl'}-#{SecureRandom.hex(12)}", model: model_id, created: Time.now.to_i,
              object: chat ? (stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion'}
      timings = Timings.new
      id = base[:id]
      generate = proc do |&emit|
        finish, usage, error = 'error', nil, nil
        begin
          notify(:start, id: id, prompt_tokens: prompt_tokens, limit: limit)
          if @observers
            progress_report = timings.on_progress
            timings.on_progress = lambda do |fields|
              progress_report&.call(fields)
              notify(:progress, id: id, processed: fields[:processed], total: fields[:total])
            end
            observed = emit
            emit = lambda do |field, value|
              notify(:progress, id: id, field: field)
              observed.call(field, value)
            end
          end
          reason, = running.synchronize { complete(prepared, request, limit, timings, &emit) }
          stats = timings.to_h
          warn format("citri %s: prefill %d tokens (%.2f tok/s), %d cached; decode %d tokens (%.2f tok/s)",
                      id, stats[:prompt_n], stats[:prompt_per_second], stats[:cache_n],
                      stats[:predicted_n], stats[:predicted_per_second])
          usage = {prompt_tokens: prompt_tokens, prompt_tokens_details: {cached_tokens: stats[:cache_n]},
                   completion_tokens: timings.predicted_n, total_tokens: prompt_tokens + timings.predicted_n}
          finish = reason
          [reason, usage, stats]
        rescue Cancelled
          finish = 'disconnect'
          raise
        rescue StandardError => e
          error = e.class.name
          raise
        ensure
          notify(:finish, id: id, finish: finish, usage: usage, timings: (timings.to_h rescue nil), error: error) if @observers
        end
      end
      if stream
        stream_response(base, chat, stream_options['include_usage'], live_timings && timings, generate, timings, progress)
      else
        complete_response(base, chat, generate)
      end
    end

    def notify(event, **fields)
      @observers&.each do |observer|
        observer.call(event, fields)
      rescue StandardError => e
        warn "citri: an observer failed on #{event}: #{e.class}: #{e.message}"
      end
    end

    # A callable body: the server passes it the connection once the headers are sent.
    def stream_response(base, chat, include_usage, live_timings, generate, progress, report)
      body = proc do |stream|
        # A thread writes, so that a slow client does not hold up the engine.
        # The chat UI abandons a stream that sends nothing for a few seconds, as
        # while the model loads or a long prompt fills; SSE comments keep it alive.
        queue = Queue.new
        gone = false
        writer = Thread.new do
          while (data = queue.pop(timeout: KEEPALIVE_SECONDS) || ": keepalive\n\n") != :end
            stream.write(data)
          end
        rescue SystemCallError, IOError
          gone = true
        end
        stop = lambda do |message|
          queue << "data: #{JSON.generate(error: {type: 'server_error', message: message})}\n\n" << "data: [DONE]\n\n" << :end
          gone = true
        end
        CREATE.synchronize { streams[queue] = stop }
        write = lambda do |data|
          raise Cancelled if gone
          queue << data
        end
        send_event = ->(obj) { write.call("data: #{JSON.generate(obj)}\n\n") }
        chunk = lambda do |field, value, finish, stats = nil|
          choice = chat ? {delta: field ? {field=>value} : {}} : {text: value || ''}
          event = base.merge(choices: [choice.merge(index: 0, finish_reason: finish)])
          event[:timings] = stats if stats
          send_event.call(event)
        end
        chunk.call(:role, 'assistant', nil) if chat
        # With return_progress, report prefill progress as llama-server does.
        progress.on_progress = lambda do |fields|
          raise Cancelled if gone
          if report
            choice = chat ? {delta: {}} : {text: ''}
            send_event.call(base.merge(choices: [choice.merge(index: 0, finish_reason: nil)], prompt_progress: fields))
          end
        end
        begin
          reason, usage, stats = generate.call { |field,value| chunk.call(field, value, nil, live_timings && live_timings.to_h) }
        rescue Cancelled
          raise
        rescue StandardError => e
          warn "citri: #{e.full_message}"
          send_event.call(error: {type: 'server_error', message: e.is_a?(AnswerFailed) ? e.message : 'Inference failed'})
          write.call("data: [DONE]\n\n")
          next
        end
        chunk.call(nil,nil,reason,stats)
        send_event.call(base.merge(choices: [], usage: usage, timings: stats)) if include_usage
        write.call("data: [DONE]\n\n")
      rescue Cancelled
        # The client closed the stream.
      ensure
        CREATE.synchronize { streams.delete(queue) }
        queue&.push(:end)
        writer&.join
        stream.close rescue nil
        response_sent
      end
      [200, {'content-type' => 'text/event-stream', 'cache-control' => 'no-cache'}, body]
    end

    def complete_response(base, chat, generate)
      message = {role: 'assistant', content: +''}
      reason, usage, stats = generate.call do |field,value|
        if field == :tool_calls
          (message[field] ||= []).concat(value.map { |call| call.reject { |key,_| key == :index } })
        else
          (message[field] ||= +'') << value
        end
      end
      message[:content] = nil if message[:tool_calls] && message[:content].empty?
      choice = chat ? {message: message} : {text: message[:content]}
      json = JSON.generate(base.merge(choices: [choice.merge(index: 0, finish_reason: reason)], usage: usage, timings: stats))
      response_sent
      [200, {'content-type' => 'application/json'}, [json]]
    end

    # Time for what need not hold up a response.
    def response_sent
      cache = prompt_cache if respond_to?(:prompt_cache)
      cache.write_back if cache.respond_to?(:write_back)
    end
  end
end
