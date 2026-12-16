import sys


def _main():
    from kite_judge.cli import main   # çağrı anında (ledger: Görev 1 ruling)
    return main()


if __name__ == "__main__":
    sys.exit(_main())
