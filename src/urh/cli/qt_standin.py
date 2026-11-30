"""
Minimal pure Python stand-in for PyQt6, so the command line interface also runs
on (headless) systems where PyQt6 is not installed.

URH's device and signal processing classes use PyQt6 for signals, settings and
a few enums, but the command line interface never runs a Qt event loop.
Therefore only this small part is functional here:

  - QObject, pyqtSignal and pyqtSlot: emit() directly calls the connected slots
  - QSettings: values are kept in memory only, so URH's default settings apply
  - Qt.CheckState, QDir.homePath(), QDir.tempPath() and QColor

Every other name (widgets, painting, threads ...) is a placeholder class,
which can be imported, referenced and subclassed but not instantiated.

Signals differ from the ones of PyQt6, keep this in mind when connecting slots in
code that is used by the command line interface:

  - a slot must take all arguments of the signal
  - a signal can not be connected to another signal
  - connect() returns nothing and emit() does not check the number of arguments
  - slots are always called in the thread that emits the signal
"""
import enum
import importlib.machinery
import os
import sys
import tempfile
import types


class PlaceholderMeta(type):
    """
    Metaclass for all classes which are not available without PyQt6
    """

    def __getattr__(cls, name: str):
        # e.g. Qt.GlobalColor.green or QApplication.setOverrideCursor
        if name.startswith("_"):
            raise AttributeError(name)

        result = create_placeholder(cls.__qualname__ + "." + name, cls.__module__)
        setattr(cls, name, result)
        return result

    def __call__(cls, *args, **kwargs):
        raise RuntimeError(
            "{} can not be used, because PyQt6 is not installed.".format(
                cls.__qualname__
            )
        )


def create_placeholder(qualname: str, module_name: str):
    name = qualname.split(".")[-1]
    return PlaceholderMeta(
        name, (), {"__module__": module_name, "__qualname__": qualname}
    )


class BoundSignal(object):
    def __init__(self):
        self.__slots = []

    def connect(self, slot):
        self.__slots.append(slot)

    def disconnect(self, slot=None):
        if slot is None and len(self.__slots) > 0:
            self.__slots.clear()
        elif slot in self.__slots:
            self.__slots.remove(slot)
        else:
            # same exception as in PyQt6
            raise TypeError("disconnect() failed, there is no such connection")

    def emit(self, *args):
        for slot in tuple(self.__slots):
            slot(*args)


class pyqtSignal(object):
    """
    A signal which calls its slots directly in the thread that emits it
    """

    def __init__(self, *arg_types, **kwargs):
        self.__name = ""

    def __set_name__(self, owner, name: str):
        self.__name = name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self

        # Stored in the instance, so this method is only called on first access
        return instance.__dict__.setdefault(self.__name, BoundSignal())


def pyqtSlot(*arg_types, **kwargs):
    return lambda function: function


class QObject(object):
    def __init__(self, parent=None):
        pass


class QSettings(object):
    """
    Settings are neither read from nor written to a file
    """

    class Format(enum.Enum):
        NativeFormat = 0
        IniFormat = 1

    class Scope(enum.Enum):
        UserScope = 0
        SystemScope = 1

    def __init__(self, fmt, scope, organization: str, application: str):
        # The location Qt uses on Linux, e.g. ~/.config/urh/urh.ini
        config_dir = os.environ.get("XDG_CONFIG_HOME", "")
        if not os.path.isabs(config_dir):
            # Like Qt, ignore a relative path
            config_dir = os.path.join(os.path.expanduser("~"), ".config")
        self.__filename = os.path.normpath(
            os.path.join(config_dir, organization, application + ".ini")
        )
        self.__values = dict()

    def fileName(self) -> str:
        return self.__filename

    def value(self, key: str, defaultValue=None, type=None):
        result = self.__values.get(key, defaultValue)
        return result if type is None or result is None else type(result)

    def setValue(self, key: str, value):
        self.__values[key] = value

    def allKeys(self) -> list:
        return list(self.__values)

    def sync(self):
        pass


class QDir(object):
    @staticmethod
    def homePath() -> str:
        return os.path.expanduser("~")

    @staticmethod
    def tempPath() -> str:
        return tempfile.gettempdir()


class Qt(metaclass=PlaceholderMeta):
    class CheckState(enum.Enum):
        Unchecked = 0
        PartiallyChecked = 1
        Checked = 2


class QColor(object):
    """
    Colors are only created for the constants in urh.settings.
    Color names and global colors are not known here, they are black.
    """

    def __init__(self, *args):
        rgba = args if len(args) in (3, 4) else (0, 0, 0)
        self.__rgba = tuple(rgba) + (255,) * (4 - len(rgba))

    @classmethod
    def fromRgb(cls, *args):
        return cls(*args)

    def red(self) -> int:
        return self.__rgba[0]

    def green(self) -> int:
        return self.__rgba[1]

    def blue(self) -> int:
        return self.__rgba[2]

    def alpha(self) -> int:
        return self.__rgba[3]


MODULES = {
    "QtCore": (QObject, pyqtSignal, pyqtSlot, QSettings, QDir, Qt),
    "QtGui": (QColor,),
    "QtWidgets": (),
    "uic": (),
}


def create_module(name: str, members) -> types.ModuleType:
    module = types.ModuleType(name, __doc__)

    def get_placeholder(attribute: str):
        if attribute.startswith("_"):
            raise AttributeError(attribute)

        result = create_placeholder(attribute, name)
        setattr(module, attribute, result)
        return result

    # see PEP 562, called for every name that is not defined in this module
    module.__getattr__ = get_placeholder
    for member in members:
        setattr(module, member.__name__, member)

    return module


# Set for the processes of devices if the stand-in is in use, see install_if_needed
ENVIRONMENT_VARIABLE = "URH_QT_STANDIN"


def is_installed() -> bool:
    return getattr(sys.modules.get("PyQt6"), "is_urh_stand_in", False)


def pyqt_is_usable() -> bool:
    """
    PyQt6 may be missing or installed without the libraries it needs (e.g. for
    OpenGL on a headless system). In the latter case QtCore can still be imported.
    """
    try:
        import PyQt6.QtCore
        import PyQt6.QtGui
        import PyQt6.QtWidgets
    except ImportError:
        return False

    return True


def install():
    """
    Make this stand-in importable as PyQt6. Only use this if PyQt6 is missing.
    """
    package = types.ModuleType("PyQt6", __doc__)
    package.__path__ = []
    package.__spec__ = importlib.machinery.ModuleSpec("PyQt6", None, is_package=True)
    package.is_urh_stand_in = True

    for name, members in MODULES.items():
        module = create_module("PyQt6." + name, members)
        module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, None)
        setattr(package, name, module)
        sys.modules[module.__name__] = module

    sys.modules["PyQt6"] = package


def install_if_needed() -> bool:
    """
    Make this stand-in importable as PyQt6 if PyQt6 can not be used.

    Devices run in own processes, which import URH on their own. They know from
    an environment variable that they have to use the stand-in as well, no matter
    how the command line interface was started (see urh/__init__.py).

    :return: True if the stand-in is in use
    """
    if is_installed():
        return True

    if pyqt_is_usable():
        return False

    # Remove what was imported of an unusable PyQt6
    for name in list(sys.modules):
        if name == "PyQt6" or name.startswith("PyQt6."):
            del sys.modules[name]

    install()
    os.environ[ENVIRONMENT_VARIABLE] = "1"
    return True
