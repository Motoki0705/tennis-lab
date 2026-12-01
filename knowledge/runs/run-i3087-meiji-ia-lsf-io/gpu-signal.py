import os
import select
import signal
import sys
import time

fd = os.open(sys.argv[1], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)

def record(event):
    os.write(fd, ("{:.9f} python {}\n".format(time.time(), event)).encode("ascii"))

def on_signal(signum, frame):
    record(signal.Signals(signum).name)

for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
    signal.signal(signum, on_signal)

record("READY")
while True:
    record("tick")
    select.select([], [], [], 0.1)
