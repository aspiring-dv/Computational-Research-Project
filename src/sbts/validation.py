"""Bandwidth validation using held-out one-step predictions."""

import numpy as np

from .simulation import conditional_means_exact


def bandwidth_scores(cases, times, bandwidths, kernel):
    """Compare one-step predictions with the last validation observation."""

    cases = list(cases)
    if len(cases) == 0:
        raise ValueError("Provide at least one case with validation paths")

    for _, validation in cases:
        if len(validation) == 0:
            raise ValueError("Each case must have validation paths")

    scores = {}
    zero_counts = {}

    for h in bandwidths:
        errors = []
        zero_count = 0

        for data, validation in cases:
            histories = validation[:, :-1]
            observed = validation[:, -1]
            means, zeros = conditional_means_exact(data, times, h, kernel, histories)
            zero_count += zeros

            if zeros == 0:
                error = means - observed
                errors.append(np.mean(error**2))

        zero_counts[h] = zero_count
        if zero_count == 0:
            scores[h] = np.mean(errors)

    return scores, zero_counts
