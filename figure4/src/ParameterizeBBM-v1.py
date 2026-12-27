"""Fit the Figure 4 BBM parameters with kappa 100 and sigma 1 Å."""

from fit_1gp2 import main


if __name__ == "__main__":
    main(kappa=100.0, sigma=1.0, mode_count=2)
