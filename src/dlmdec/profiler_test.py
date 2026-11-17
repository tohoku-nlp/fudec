import pytest

from .profiler import Profiler, Stats


class TestProfiler:
    def test_current(self) -> None:
        with Profiler().profile() as profiler:
            assert Profiler.current().profiler.unwrap() is profiler

    def test_current_empty(self) -> None:
        assert Profiler.current().profiler.is_none()

    def test_profile(self) -> None:
        with Profiler.current().measure("outside"):
            pass
        with Profiler().profile() as profiler, Profiler.current().measure("inside"):
            pass
        with Profiler.current().measure("outside"):
            pass

        assert set(profiler.result()) == {"inside"}

    def test_profile_nested(self) -> None:
        with Profiler().profile() as outer:
            with Profiler.current().measure("outer"):
                pass
            with Profiler().profile() as inner, Profiler.current().measure("inner"):
                pass
            with Profiler.current().measure("outer"):
                pass

        outer_calls = {name: stats.ncalls for name, stats in outer.result().items()}
        inner_calls = {name: stats.ncalls for name, stats in inner.result().items()}
        assert outer_calls == {"outer": 2}
        assert inner_calls == {"inner": 1}

    def test_scope(self) -> None:
        with Profiler().profile() as profiler:
            with profiler.scope("model"), profiler.measure("forward"):
                pass
            with profiler.measure("forward"):
                pass

        assert set(profiler.result()) == {"model/forward", "forward"}

    @pytest.mark.parametrize("nitems", [1, 2])
    def test_measure(self, monkeypatch: pytest.MonkeyPatch, nitems: int) -> None:
        clock = iter([1.0, 3.0, 5.0, 8.0])
        monkeypatch.setattr("dlmdec.profiler.perf_counter", lambda: next(clock))
        profiler = Profiler()

        with profiler.profile():
            with profiler.measure("predict", nitems):
                pass
            with profiler.measure("predict", nitems):
                pass

        assert profiler.result() == {"predict": Stats(5.0, 2, nitems * 2)}

    def test_result(self) -> None:
        with Profiler().profile() as profiler:
            with Profiler.current().measure("predict"):
                pass
            actual = profiler.result()
            with Profiler.current().measure("predict"):
                pass

        assert actual["predict"].ncalls == 1


class TestCurrentProfiler:
    def test_scope(self) -> None:
        with (
            Profiler().profile() as profiler,
            Profiler.current().scope("model") as actual,
        ):
            assert actual is profiler

    def test_scope_empty(self) -> None:
        with Profiler.current().scope("model") as actual:
            assert actual is None

    def test_measure(self) -> None:
        with (
            Profiler().profile() as profiler,
            Profiler.current().measure("forward", nitems=2),
        ):
            pass

        assert profiler.result()["forward"].nitems == 2

    def test_measure_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("dlmdec.profiler.perf_counter", pytest.fail)

        with Profiler.current().measure("forward"):
            executed = True

        assert executed
