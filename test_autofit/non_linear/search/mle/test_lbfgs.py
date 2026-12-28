import warnings
from pathlib import Path

import numpy as np
import pytest

import autofit as af

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

def test__explicit_params():
    with pytest.warns(UserWarning, match="af.LBFGS ignores disp, iprint"):
        search = af.LBFGS(
            tol=0.2,
            disp=True,
            maxcor=11,
            ftol=2.,
            gtol=3.,
            eps=4.,
            maxfun=25000,
            maxiter=26000,
            iprint=-2,
            maxls=21,
            initializer=af.InitializerBall(lower_limit=0.2, upper_limit=0.8),
            iterations_per_full_update=10,
            number_of_cores=2,
        )

    assert search.tol == 0.2
    assert search.options["maxcor"] == 11
    assert search.options["ftol"] == 2.
    assert search.options["gtol"] == 3.
    assert search.options["eps"] == 4.
    assert search.options["maxfun"] == 25000
    assert search.options["maxiter"] == 26000
    assert search.options["maxls"] == 21

    # Accepted for API stability but never forwarded: scipy deprecated the
    # L-BFGS-B ``disp`` / ``iprint`` options in 1.15.
    assert search.iprint == -2
    assert search.disp is True
    assert "iprint" not in search.options
    assert "disp" not in search.options
    assert isinstance(search.initializer, af.InitializerBall)
    assert search.initializer.lower_limit == 0.2
    assert search.initializer.upper_limit == 0.8
    assert search.iterations_per_full_update == 10
    assert search.number_of_cores == 2

    search = af.LBFGS()

    assert search.tol is None
    assert search.options["maxcor"] == 10
    assert search.options["ftol"] == 2.220446049250313e-09
    assert search.options["gtol"] == 1e-05
    assert search.options["eps"] == 1e-08
    assert search.options["maxfun"] == 15000
    assert search.options["maxiter"] == 15000
    assert search.options["maxls"] == 20
    assert search.iprint == -1
    assert search.disp is False
    assert "iprint" not in search.options
    assert "disp" not in search.options
    assert isinstance(search.initializer, af.InitializerBall)


@pytest.mark.parametrize("cls", [af.BFGS, af.LBFGS])
def test__scipy_knows_every_option_it_is_passed(cls):
    from scipy import optimize

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        search = cls(disp=None)
        result = optimize.minimize(
            fun=lambda x: np.sum((x - 1.0) ** 2),
            x0=np.zeros(2),
            method=search.method,
            options=search.options,
        )

    assert result.x == pytest.approx(np.ones(2), abs=1e-4)


def test__bfgs_warning_names_a_script_in_a_folder_beside_the_package():
    # The folder's name starts with the package's, as that of a clone of a workspace does.
    script = f"{Path(af.__file__).parent}_workspace/fit.py"
    code = compile("import autofit as af\naf.BFGS(ftol=1e-3)\n", script, "exec")

    with pytest.warns(UserWarning, match="af.BFGS ignores ftol: ") as record:
        exec(code, {})

    assert (record[0].filename, record[0].lineno) == (script, 2)


def test__bfgs_warns_of_an_explicit_option_it_does_not_have():
    with pytest.warns(UserWarning, match="af.BFGS ignores ftol, maxfun: ") as record:
        search = af.BFGS(ftol=1e-3, maxfun=100, gtol=1e-3)

    assert record[0].filename == __file__
    assert search.options == {
        "disp": False,
        "eps": 1e-08,
        "gtol": 1e-3,
        "maxiter": 15000,
    }
