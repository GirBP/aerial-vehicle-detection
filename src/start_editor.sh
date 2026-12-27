#!/bin/zsh
# Start the box editor as a process of its own (it outlives the terminal, the app and any other session that started it).
# A server that answers is left alone; one that hangs is stopped first. Log: data/review/server.log
cd "${0:A:h}/.." || exit 1
PORT=8890; URL="http://127.0.0.1:$PORT"
alive() { [ "$(curl -s -m 3 "$URL/api/ping")" = '{"ok": true}' ]; }
alive && exit 0
for pid in $(lsof -tnP -iTCP:$PORT -sTCP:LISTEN); do
  if [[ "$(ps -o command= -p $pid)" == *review_app.py* ]]; then kill $pid; sleep 1; kill -9 $pid 2>/dev/null
  else echo "Порт $PORT зайняла інша програма (процес $pid)" >&2; exit 1; fi
done
nohup .venv/bin/python src/review_app.py --port $PORT >> data/review/server.log 2>&1 < /dev/null &!
for i in {1..40}; do sleep 0.25; alive && exit 0; done
echo "Сервер не запустився, див. data/review/server.log" >&2; exit 1
