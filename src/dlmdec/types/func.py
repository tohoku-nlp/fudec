import abc
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self, override


class Option[T](metaclass=abc.ABCMeta):
    """Represents an optional value."""

    @staticmethod
    def some(val: T) -> Option[T]:
        """Wraps a value.

        Args:
            val (T): Value.

        Returns:
            Option[T]: `Some` containing `val`.
        """
        return Some(val)

    @staticmethod
    def none() -> Option[T]:
        """Returns an empty option.

        Returns:
            Option[T]: Empty option.
        """
        return Nothing[T]()

    def is_some(self) -> bool:
        """Returns whether a value is present.

        Returns:
            bool: `True` for `Some`, otherwise `False`.
        """
        return isinstance(self, Some)

    def is_none(self) -> bool:
        """Returns whether a value is absent.

        Returns:
            bool: `True` for `Nothing`, otherwise `False`.
        """
        return isinstance(self, Nothing)

    @staticmethod
    def from_optional(val: T | None) -> Option[T]:
        """Converts an optional value to an option.

        Args:
            val (T | None): Optional value.

        Returns:
            Option[T]: `Nothing` for `None`, otherwise `Some` containing `val`.
        """
        if val is None:
            return Nothing[T]()
        return Some(val)

    def to_optional(self) -> T | None:
        """Returns the contained value or `None`.

        Returns:
            T | None: Contained value, or `None` for `Nothing`.
        """
        if self.is_none():
            return None
        return self.unwrap()

    def map[U](self, f: Callable[[T], U]) -> Option[U]:
        """Applies a function to the contained value.

        Args:
            f (Callable[[T], U]): Function to apply.

        Returns:
            Option[U]: `Some` containing the result, or `Nothing` if empty.
        """
        if self.is_none():
            return Nothing[U]()
        return Some(f(self.unwrap()))

    def flatmap[U](self, f: Callable[[T], Option[U]]) -> Option[U]:
        """Applies a function that returns an option.

        Args:
            f (Callable[[T], Option[U]]): Function to apply.

        Returns:
            Option[U]: Result of `f`, or `Nothing` if empty.
        """
        if self.is_none():
            return Nothing[U]()
        return f(self.unwrap())

    and_then = flatmap

    def then(self, f: Callable[[T], None]) -> None:
        """Calls a function with the contained value when present.

        Args:
            f (Callable[[T], None]): Function to call.
        """
        if self.is_some():
            return f(self.unwrap())

    def or_t(self, optb: Option[T]) -> Option[T]:
        """Returns this option or an alternative.

        Args:
            optb (Option[T]): Alternative option.

        Returns:
            Option[T]: `self` if it contains a value, otherwise `optb`.
        """
        if self.is_none():
            return optb
        return self

    def or_else(self, f: Callable[[], Option[T]]) -> Option[T]:
        """Returns this option or computes an alternative.

        Args:
            f (Callable[[], Option[T]]): Function that returns an alternative option.

        Returns:
            Option[T]: `self` if it contains a value, otherwise the result of `f`.
        """
        if self.is_none():
            return f()
        return self

    @abc.abstractmethod
    def unwrap(self) -> T:
        """Returns the contained value.

        Returns:
            T: Contained value.

        Raises:
            ValueError: If this option is empty.
        """
        ...

    def unwrap_or(self, x: T) -> T:
        """Returns the contained value or a default.

        Args:
            x (T): Default value.

        Returns:
            T: Contained value, or `x` if empty.
        """
        if self.is_none():
            return x
        return self.unwrap()

    def unwrap_or_else(self, f: Callable[[], T]) -> T:
        """Returns the contained value or computes a default.

        Args:
            f (Callable[[], T]): Function that returns a default value.

        Returns:
            T: Contained value, or the result of `f` if empty.
        """
        if self.is_none():
            return f()
        return self.unwrap()


@dataclass
class Some[T](Option[T]):
    """Stores a value.

    Attributes:
        _val (T): Contained value.
    """

    _val: T

    @override
    def unwrap(self) -> T:
        """Returns the contained value.

        Returns:
            T: Contained value.
        """
        return self._val

    def __bool__(self) -> bool:
        return True


class Singleton:
    """Creates one shared instance per class."""

    _instance: Self

    def __new__(cls) -> Self:
        if "_instance" not in cls.__dict__:
            cls._instance = super().__new__(cls)
        return cls._instance


@dataclass(frozen=True)
class Nothing[T](Option[T], Singleton):
    """Represents the absence of a value."""

    @override
    def unwrap(self) -> T:
        """Raises an error for an empty option.

        Raises:
            ValueError: Always.
        """
        raise ValueError("called `Option.unwrap()` on a `NONE` value.")

    def __bool__(self) -> bool:
        return False


NONE = Nothing[object]()
