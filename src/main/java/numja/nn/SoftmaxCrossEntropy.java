package numja.nn;

import numja.ndarray;
import numja.np;

public class SoftmaxCrossEntropy {
    private ndarray probabilities;
    private ndarray targets;

    public double forward(ndarray scores, ndarray labels) {
        probabilities = np.softmax(scores, -1);
        //One-hot: row 3 of eye is 0 0 0 1 0 ...
        targets = np.eye(scores.shape()[1]).get(labels).astype(scores.dtype());
        //log(0) is -infinity
        ndarray safe = np.maximum(probabilities, 1e-12);
        return -targets.mul(np.log(safe)).sum().item() / labels.size();
    }

    //softmax and cross entropy together give just prediction - target
    public ndarray backward() {
        return probabilities.sub(targets).div(targets.shape()[0]);
    }
}
