package numja.nn;

import java.util.List;
import numja.ndarray;

public abstract class Layer {
    //training is true only while learning (Dropout and BatchNorm need it)
    public abstract ndarray forward(ndarray input, boolean training);

    //Takes the gradient of the output, returns the gradient of the input
    public abstract ndarray backward(ndarray gradient);

    public List<Parameter> parameters() {
        return List.of();
    }
}
