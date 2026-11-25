import pytest
import imaging.dehaze_transmission as mod

CASES = [
    ("atmosphere_per_tile", (1,)),
    ("transmission_floor", (1,)),
    ("guided_filter_refine", (1,)),
    ("height_fog_model", (1,)),
    ("adapt_per_scene", (1,)),
    ("compare_result", (1,)),
    ("load", (1,)),
    ("estimate", (1,)),
    ("dehaze", (1,)),
    ("export", (1,)),
    ("validate_dehaze", (1,)),
    ("metrics", (1,)),
    ("audit", (1,)),
    ("fallback", (1,)),
    ("determinism", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
