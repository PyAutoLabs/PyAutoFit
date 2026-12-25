import autofit as af
from autonerves.dictable import from_dict, to_dict


def test_has():
    model_object = af.ModelObject()
    assert not model_object.has(af.ex.Gaussian)

    model_object.gaussian = af.ex.Gaussian()
    assert model_object.has(af.ex.Gaussian)

    assert model_object.has((af.ex.Gaussian, str))


def test_instance_attributes_are_set():
    """
    A class can write state which is not a constructor argument under `attributes`.
    """
    gaussian_dict = to_dict(af.ex.Gaussian(centre=1.0))
    gaussian_dict["attributes"] = {"note": 2.0, "pair": to_dict((3.0, 4.0))}

    gaussian = from_dict(gaussian_dict)

    assert isinstance(gaussian, af.ex.Gaussian)
    assert gaussian.centre == 1.0
    assert gaussian.note == 2.0
    assert gaussian.pair == (3.0, 4.0)
