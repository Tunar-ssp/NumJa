package numja.nn;

import numja.ndarray;
import numja.np;

//max(0, x)
public class ReLU extends Layer {
    private ndarray positive;

    @Override
    public ndarray forward(ndarray input, boolean training) {
        positive = input.gt(0);
        return np.maximum(input, 0);
    }

    @Override
    public ndarray backward(ndarray gradient) {
        return gradient.mul(positive);
    }
}
