"""Fast smoke test on new source tasks with the kernel actor and no learned weights."""
import numpy as np
from donor.source import trial
from .format import digest
from .procedure import OPS


def main():
    for program in ['1111','2312','4635','6554','idea']:
        a=trial(program,32,'smoke',0)
        b=trial(program,32,'smoke',0)
        assert a==b and len(a['count'])==6 and len(a['probes'])==16
        print(program,a['count'],round(a['area'],4),a['memory_sha'][:12])


if __name__=='__main__':
    main()
