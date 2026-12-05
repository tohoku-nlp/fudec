import torch

from .llada import Llada


class TestLlada:
    def test_new_state(self, model_llada: Llada) -> None:
        eos_id = model_llada.eos_ids[0]
        inputs = [torch.tensor([eos_id, 4]), torch.tensor([5])]

        state = model_llada.new_state(inputs)

        expected = torch.tensor([[True, True], [False, True]])
        torch.testing.assert_close(state.prompt_mask, expected)

    @torch.no_grad()
    def test_forward(self, model_llada: Llada) -> None:
        state = model_llada.new_state([torch.tensor([4, 5])])
        mask_id = model_llada.mask_id
        canvas = torch.tensor([[6, mask_id, mask_id, mask_id]])

        actual, _ = model_llada.forward(canvas, slice(1, 3), state)

        full_ids = torch.tensor([[4, 5, 6, mask_id, mask_id, mask_id]])
        output = model_llada.model(
            input_ids=full_ids, use_cache=False, return_dict=True
        )
        expected = output.logits[:, 3:5].float()
        torch.testing.assert_close(actual, expected)
