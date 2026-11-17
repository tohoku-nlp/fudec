from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from typing import Self

from dlmdec.types.func import Option

_prf_ctx: ContextVar[tuple[Profiler, tuple[str, ...]] | None] = ContextVar(
    "_prf_ctx", default=None
)


@dataclass(frozen=True, slots=True)
class Stats:
    """Stores runtime statistics.

    Attributes:
        elapsed (float): Accumulated elapsed time in seconds.
        ncalls (int): Accumulated call count.
        nitems (int): Accumulated item count.
    """

    elapsed: float = 0.0
    ncalls: int = 0
    nitems: int = 0


@dataclass
class Profiler:
    """Stores profiling statistics."""

    _stats: dict[str, Stats] = field(default_factory=dict, init=False, repr=False)

    @staticmethod
    def current() -> CurrentProfiler:
        """Returns a reference to the current profiler.

        Returns:
            CurrentProfiler: Reference to the current profiler.
        """
        context = _prf_ctx.get()
        return CurrentProfiler(
            Option[Profiler].from_optional(context[0] if context is not None else None)
        )

    @contextmanager
    def profile(self) -> Generator[Self]:
        """Collects profiling statistics.

        Yields:
            Self: Profiler for the current scope.
        """
        with _prf_ctx.set((self, ())):
            yield self

    @contextmanager
    def scope(self, name: str) -> Generator[Self]:
        """Groups measurements under a name.

        Args:
            name (str): Scope name.

        Yields:
            Self: Profiler for the current scope.
        """
        context = _prf_ctx.get()
        path = context[1] if context is not None and context[0] is self else ()
        with _prf_ctx.set((self, (*path, name))):
            yield self

    @contextmanager
    def measure(self, name: str, nitems: int = 1) -> Generator[None]:
        """Measures elapsed time and counts calls and items.

        Args:
            name (str): Measurement name.
            nitems (int): Item count.
        """
        context = _prf_ctx.get()
        path = context[1] if context is not None and context[0] is self else ()
        name = "/".join((*path, name))
        start = perf_counter()
        try:
            yield
        finally:
            elapsed = perf_counter() - start
            prev_stats = self._stats.get(name) or Stats()
            self._stats[name] = Stats(
                prev_stats.elapsed + elapsed,
                prev_stats.ncalls + 1,
                prev_stats.nitems + nitems,
            )

    def result(self) -> dict[str, Stats]:
        """Returns a snapshot of the statistics.

        Returns:
            dict[str, Stats]: Statistics per measurement name.
        """
        return dict(self._stats)


@dataclass(frozen=True, slots=True)
class CurrentProfiler:
    """Applies profiling operations when a profiler is available.

    Attributes:
        profiler (Option[Profiler]): Profiler.
    """

    profiler: Option[Profiler]

    def scope(self, name: str) -> AbstractContextManager[Profiler | None]:
        """Groups measurements under a name.

        Args:
            name (str): Scope name.

        Returns:
            AbstractContextManager[Profiler | None]: Profiling scope.
        """
        scope: Option[AbstractContextManager[Profiler | None]] = self.profiler.map(
            lambda p: p.scope(name)
        )
        return scope.unwrap_or_else(nullcontext)

    def measure(self, name: str, nitems: int = 1) -> AbstractContextManager[None]:
        """Measures elapsed time and counts calls and items.

        Args:
            name (str): Measurement name.
            nitems (int): Item count.

        Returns:
            AbstractContextManager[None]: Measurement scope.
        """
        measurement: Option[AbstractContextManager[None]] = self.profiler.map(
            lambda p: p.measure(name, nitems)
        )
        return measurement.unwrap_or_else(nullcontext)
