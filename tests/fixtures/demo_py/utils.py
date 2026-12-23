CONST = 42


def helper():
    return CONST


def greeter():
    return "hi"


class Base:
    def method(self):
        return 1


class Derived(Base):
    def method(self):
        return 2