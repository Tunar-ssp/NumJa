package numja.nn;

import java.util.List;
import numja.ndarray;
import numja.np;

// Gives every column of the batch mean 0 and variance 1, then scales it with learned numbers:
//   output = gamma * (input - mean) / sqrt(variance + epsilon) + beta
public class BatchNorm extends Layer {
    private static final double EPSILON = 1e-5; // no division by zero
    private static final double MOMENTUM = 0.9;

    private final Parameter gamma;
    private final Parameter beta;
    // Averages over the last batches. They are used after training, when there may be only one sample.
    private final Parameter runningMean;
    private final Parameter runningVariance;

    private boolean training;
    private ndarray normalized;
    private ndarray deviation;

    public BatchNorm(int size) {
        int[] shape = {1, size};
        this.gamma = new Parameter("gamma", np.ones(shape, np.float32), true);
        this.beta = new Parameter("beta", np.zeros(shape, np.float32), true);
        this.runningMean = new Parameter("mean", np.zeros(shape, np.float32), false);
        this.runningVariance = new Parameter("variance", np.ones(shape, np.float32), false);
    }

    @Override
    public ndarray forward(ndarray input, boolean training) {
        this.training = training;
        ndarray mean = runningMean.value;
        ndarray variance = runningVariance.value;
        if (training) {
            mean = input.mean(0, true);
            variance = input.var(0, true);
            runningMean.value = runningMean.value.mul(MOMENTUM).add(mean.mul(1 - MOMENTUM));
            runningVariance.value = runningVariance.value.mul(MOMENTUM).add(variance.mul(1 - MOMENTUM));
        }
        deviation = np.sqrt(variance.add(EPSILON));
        normalized = input.sub(mean).div(deviation);
        return normalized.mul(gamma.value).add(beta.value);
    }

    @Override
    public ndarray backward(ndarray gradient) {
        gamma.gradient = gradient.mul(normalized).sum(0, true);
        beta.gradient = gradient.sum(0, true);

        ndarray g = gradient.mul(gamma.value);
        if (training) {
            // The mean and the variance also depend on the input, and these two terms are their part:
            // g - mean(g) is for the mean, and normalized * mean(g * normalized) is for the variance.
            g = g.sub(g.mean(0, true)).sub(normalized.mul(g.mul(normalized).mean(0, true)));
        }
        return g.div(deviation);
    }

    @Override
    public List<Parameter> parameters() {
        return List.of(gamma, beta, runningMean, runningVariance);
    }
}
