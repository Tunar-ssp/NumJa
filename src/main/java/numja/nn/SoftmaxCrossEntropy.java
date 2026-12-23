package numja.nn;

import numja.ndarray;
import numja.np;

// The loss for classification: -log(probability given to the correct class), averaged over the batch.
// It includes the softmax, so the network ends with a Dense layer.
public class SoftmaxCrossEntropy {
    private ndarray probabilities;
    private ndarray targets;

    // scores: one row per sample.   labels: the number of the correct class for every sample.
    public double forward(ndarray scores, ndarray labels) {
        probabilities = np.softmax(scores, -1);
        // Row 3 of the identity matrix is 0 0 0 1 0 ..., which is exactly the target for class 3.
        targets = np.eye(scores.shape()[1]).get(labels).astype(scores.dtype());
        // A probability can round down to exactly 0, and log(0) is -infinity.
        ndarray safe = np.maximum(probabilities, 1e-12);
        return -targets.mul(np.log(safe)).sum().item() / labels.size();
    }

    // For softmax and cross entropy together, the gradient is simply: probabilities - targets.
    public ndarray backward() {
        return probabilities.sub(targets).div(targets.shape()[0]);
    }
}
