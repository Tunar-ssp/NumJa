package numja.nn;

import numja.ndarray;
import numja.np;

// Like Sigmoid, but between -1 and 1
public class Tanh extends Layer {
    private ndarray output;

    @Override
    public ndarray forward(ndarray input, boolean training) {
        output = np.tanh(input);
        return output;
    }

    // The slope of tanh is 1 - tanh^2.
    @Override
    public ndarray backward(ndarray gradient) {
        return gradient.mul(np.subtract(1.0, output.mul(output)));
    }
}
