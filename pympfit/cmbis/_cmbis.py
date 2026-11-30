"""Settings for dipole-constrained MBIS (cMBIS) charge generation."""

from pydantic import Field

from pympfit.mbis._mbis import MBISSettings


class CMBISSettings(MBISSettings):
    """Settings for dipole-constrained MBIS (cMBIS).

    Inherits the QM and integration-grid controls from :class:`MBISSettings`
    (``basis``, ``method``, ``dft_radial_points``, ``dft_spherical_points``, ...)
    and adds the stockholder and dipole-constraint convergence controls. cMBIS
    constrains the atomic charges to reproduce the molecular dipole
    (Mikkelsen & Jensen, JCTC 2025, 21, 1179).
    """

    isa_convergence: float = Field(
        1e-10, description="Max |delta charge| for the MBIS self-consistency loop."
    )
    isa_max_iter: int = Field(
        2000, description="Maximum MBIS self-consistency iterations."
    )
    constraint_convergence: float = Field(
        1e-12, description="Max |dipole residual| for the constraint Newton solve."
    )
    constraint_max_iter: int = Field(
        50, description="Maximum Newton iterations for the dipole constraint."
    )
