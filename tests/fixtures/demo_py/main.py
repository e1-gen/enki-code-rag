from utils import helper, greeter
import math


def run():
    h = helper()
    return h + 1


def start():
    return run() + greeter().upper()


class App:
    def __init__(self):
        self.name = "app"

    def greet(self):
        return greeter()

    def call_run(self):
        return run()