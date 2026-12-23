package numja.nn;

import numja.ndarray;
import numja.np;

// Turns every row into probabilities that sum to 1.
//
// To train a classifier, leave this layer out and use SoftmaxCrossEntropy as the loss. It does
// both steps at once, and stays exact when a probability becomes almost 0.
public class Softmax extends Layer {
    private ndarray output;

    @Override
    public ndarray forward(ndarray input, boolean training) {
        output = np.softmax(input, -1);
        return output;
    }

    // Every output depends on every input of its row:
    //   d p_i / d x_j = p_i * (1 if i == j else 0) - p_i * p_j
    // Multiplied with the gradient g and summed over i, that is  p_j * (g_j - sum(g * p)).
    @Override
    public ndarray backward(ndarray gradient) {
        ndarray average = gradient.mul(output).sum(-1, true);
        return output.mul(gradient.sub(average));
    }
}
