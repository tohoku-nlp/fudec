import pytest

from .func import NONE, Nothing, Option, Singleton, Some


class TestOption:
    @pytest.mark.parametrize("value", [0, None])
    def test_some(self, value: int | None) -> None:
        assert Option[int | None].some(value).unwrap() is value

    def test_none(self) -> None:
        assert Option[int].none() is Option[str].none() is NONE

    @pytest.mark.parametrize(
        "opt, expected", [(Some(0), True), (Nothing[int](), False)]
    )
    def test_is_some(self, opt: Option[int], expected: bool) -> None:
        assert opt.is_some() is expected

    @pytest.mark.parametrize(
        "opt, expected", [(Some(0), False), (Nothing[int](), True)]
    )
    def test_is_none(self, opt: Option[int], expected: bool) -> None:
        assert opt.is_none() is expected

    @pytest.mark.parametrize("value, expected", [(0, Some(0)), (None, Nothing[int]())])
    def test_from_optional(self, value: int | None, expected: Option[int]) -> None:
        assert Option[int].from_optional(value) == expected

    @pytest.mark.parametrize(
        "opt, expected",
        [(Some(0), 0), (Some(None), None), (Nothing[int | None](), None)],
    )
    def test_to_optional(self, opt: Option[int | None], expected: int | None) -> None:
        assert opt.to_optional() == expected

    @pytest.mark.parametrize(
        "opt, expected", [(Some(0), Some("0")), (Nothing[int](), Nothing[str]())]
    )
    def test_map(self, opt: Option[int], expected: Option[str]) -> None:
        assert opt.map(str) == expected

    def test_map_empty(self) -> None:
        def unexpected(value: int) -> str:
            pytest.fail("The callback must not run for Nothing.")

        actual = Option[int].none().map(unexpected)

        assert actual is NONE

    @pytest.mark.parametrize("result", [Some("0"), Nothing[str]()])
    def test_flatmap(self, result: Option[str]) -> None:
        actual = Some(0).flatmap(lambda _: result)

        assert actual is result

    def test_flatmap_empty(self) -> None:
        def unexpected(value: int) -> Option[str]:
            pytest.fail("The callback must not run for Nothing.")

        actual = Option[int].none().flatmap(unexpected)

        assert actual is NONE

    @pytest.mark.parametrize("result", [Some("0"), Nothing[str]()])
    def test_and_then(self, result: Option[str]) -> None:
        assert Some(0).and_then(lambda _: result) is result

    @pytest.mark.parametrize("opt, expected", [(Some(0), [0]), (Nothing[int](), [])])
    def test_then(self, opt: Option[int], expected: list[int]) -> None:
        values: list[int] = []

        opt.then(values.append)

        assert values == expected

    @pytest.mark.parametrize(
        "opt, expected", [(Some(0), Some(0)), (Nothing[int](), Some(1))]
    )
    def test_or_t(self, opt: Option[int], expected: Option[int]) -> None:
        assert opt.or_t(Some(1)) == expected

    @pytest.mark.parametrize(
        "opt, expected", [(Some(0), Some(0)), (Nothing[int](), Some(1))]
    )
    def test_or_else(self, opt: Option[int], expected: Option[int]) -> None:
        assert opt.or_else(lambda: Some(1)) == expected

    def test_or_else_lazy(self) -> None:
        def unexpected() -> Option[int]:
            pytest.fail("The callback must not run for Some.")

        opt = Some(0)

        assert opt.or_else(unexpected) is opt

    @pytest.mark.parametrize("opt, expected", [(Some(0), 0), (Nothing[int](), 1)])
    def test_unwrap_or(self, opt: Option[int], expected: int) -> None:
        assert opt.unwrap_or(1) == expected

    @pytest.mark.parametrize("opt, expected", [(Some(0), 0), (Nothing[int](), 1)])
    def test_unwrap_or_else(self, opt: Option[int], expected: int) -> None:
        assert opt.unwrap_or_else(lambda: 1) == expected

    def test_unwrap_or_else_lazy(self) -> None:
        def unexpected() -> int:
            pytest.fail("The callback must not run for Some.")

        assert Some(0).unwrap_or_else(unexpected) == 0


class TestSingleton:
    def test_new(self) -> None:
        assert Singleton() is Singleton()

    def test_new_subclass(self) -> None:
        class Child(Singleton):
            pass

        Singleton()

        assert type(Child()) is Child


class TestSome:
    def test_unwrap(self) -> None:
        value: list[int] = []

        assert Some(value).unwrap() is value

    @pytest.mark.parametrize("value", [0, None])
    def test_bool(self, value: int | None) -> None:
        assert bool(Some(value))


class TestNothing:
    def test_unwrap(self) -> None:
        with pytest.raises(ValueError):
            Nothing[int]().unwrap()

    def test_bool(self) -> None:
        assert not bool(Nothing[int]())
