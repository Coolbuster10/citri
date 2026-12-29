module Citri
  # Rack middleware that logs failed requests to the server's rack.errors:
  #
  #   <method> <uri>[ <status>][: <description>]
  #
  # The descriptions are what the application writes to rack.errors with puts.
  # They wait until the status is known; after that, as while a reply streams,
  # they go out at once. An error status without a description gets a line too.
  class ErrorLog
    class Stream
      def initialize(io, request)
        @io, @request, @held = io, request, []
      end

      def puts(description)
        return @held << description if @held
        emit("#{@request}: #{description}")
      end

      def write(text) = @io.write(text)
      def flush = @io.flush

      # The status is known, or nil if the application raised.
      def release(status)
        @request += " #{status}" if status
        held, @held = @held, nil
        held.each { |description| puts(description) }
        emit(@request) if held.empty? && status && status >= 400
      end

      private

      def emit(line)
        @io.puts(line)
        @io.flush
      end
    end

    def initialize(app)
      @app = app
    end

    def call(env)
      query = env['QUERY_STRING'].to_s
      uri = "#{env['SCRIPT_NAME']}#{env['PATH_INFO']}#{"?#{query}" unless query.empty?}"
      # A request must not be able to forge a line.
      uri = uri.b.gsub(/[^!-~]/n) { |c| format('\\x%02x', c.ord) }
      errors = Stream.new(env['rack.errors'], "#{env['REQUEST_METHOD']} #{uri}")
      response = @app.call(env.merge('rack.errors' => errors))
    ensure
      errors&.release(response&.first)
    end
  end
end
