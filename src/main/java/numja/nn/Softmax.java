package numja.nn;

import numja.ndarray;
import numja.np;

public class Softmax extends Layer {
    private ndarray output;

    @Override
    public ndarray forward(ndarray input, boolean training) {
        output = np.softmax(input, -1);
        return output;
    }

    //derivative: p * (g - sum(g * p))
    @Override
    public ndarray backward(ndarray gradient) {
        ndarray average = gradient.mul(output).sum(-1, true);
        return output.mul(gradient.sub(average));
    }
}
