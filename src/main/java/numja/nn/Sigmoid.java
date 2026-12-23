package numja.nn;

import numja.ndarray;
import numja.np;

// 1 / (1 + exp(-x)), always between 0 and 1
public class Sigmoid extends Layer {
    private ndarray output;

    @Override
    public ndarray forward(ndarray input, boolean training) {
        output = np.divide(1.0, np.exp(np.negative(input)).add(1.0));
        return output;
    }

    // The slope of the sigmoid is s * (1 - s).
    @Override
    public ndarray backward(ndarray gradient) {
        return gradient.mul(output).mul(np.subtract(1.0, output));
    }
}
