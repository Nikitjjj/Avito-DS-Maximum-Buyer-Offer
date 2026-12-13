import sys

from src.launch import run


if __name__ == "__main__":
    run("evaluate", *sys.argv[1:])
