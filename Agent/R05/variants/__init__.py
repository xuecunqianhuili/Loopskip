"""H only. Adapt the logging type after all motor commands have been returned."""
import sys

def serializable(install):
    def with_logger(policy,server,pl):
        install(policy,server,pl)
        original=server._record
        def record(obs,trace,raw,telemetry):
            result=original(obs,trace,raw,telemetry)
            trace[-1]['hold']=bool(trace[-1]['hold'])
            return result
        server._record=record
    return with_logger

if sys.argv[0].endswith('evaluator.py') and sys.argv[1:]==['H']:
    from . import grip_hold
    grip_hold.install=serializable(grip_hold.install)
