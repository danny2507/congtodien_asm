import numpy as np
import pytest
from meterread.evaluation.alignment import validate_geometry,align_native,make_inputs,VARIANTS
from meterread.evaluation.super_resolution import adapt_counter_crop


def geometry():
    return {'top':[[x,0] for x in (0,20,40,60,80,99)],
            'bottom':[[x,39] for x in (0,20,40,60,80,99)]}


def test_original_alignment_retains_previous_model_input_exactly():
    image=np.random.default_rng(9).integers(0,256,size=(40,100,3),dtype='uint8')
    native,lr,ref=make_inputs(image,geometry(),'original')
    np.testing.assert_array_equal(native,image)
    np.testing.assert_array_equal(lr,adapt_counter_crop(image,'00152',(24,96)))
    np.testing.assert_array_equal(ref,adapt_counter_crop(image,'00152',(48,192)))


def test_per_wheel_alignment_preserves_order_and_neutral_slot_is_unobserved():
    image=np.zeros((40,100,3),dtype='uint8')
    for k in range(5):image[:,20*k:20*(k+1)]=(k+1)*35
    native,lr,ref=make_inputs(image,geometry(),'per_wheel')
    assert lr.shape==(24,96,3) and ref.shape==(48,192,3)
    centers=[lr[12,16*k+8,0] for k in range(5)]
    np.testing.assert_allclose(centers,[35,70,105,140,175],atol=1)
    full=make_inputs(image,geometry(),'per_wheel_5slot')[1]
    assert full[12,-5,0]>lr[12,-5,0]
    gray=align_native(image,geometry(),'per_wheel_gray')
    np.testing.assert_array_equal(gray[:,:,0],gray[:,:,1])


def test_perspective_rectification_and_geometry_reject_bad_boundaries():
    image=np.random.default_rng(4).integers(0,256,size=(40,100,3),dtype='uint8')
    for variant in VARIANTS:
        native,lr,ref=make_inputs(image,geometry(),variant)
        assert native.dtype==np.uint8 and lr.shape==(24,96,3) and ref.shape==(48,192,3)
    bad=geometry();bad['top'][2][0]=120
    with pytest.raises(ValueError,match='outside'):validate_geometry(bad,image.shape)
    bad=geometry();bad['top'][2][0]=5
    with pytest.raises(ValueError,match='left to right'):validate_geometry(bad,image.shape)
    bad=geometry();bad['bottom'][0][1]=0
    with pytest.raises(ValueError,match='Bottom'):validate_geometry(bad,image.shape)
