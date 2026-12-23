package numja.nn;

import java.util.ArrayList;
import java.util.List;
import numja.DType;
import numja.ndarray;

// Layers one after another. It is a layer itself, so it can be used inside another Sequential.
public class Sequential extends Layer {
    private final Layer[] layers;

    public Sequential(Layer... layers) {
        this.layers = layers.clone();
    }

    @Override
    public ndarray forward(ndarray input, boolean training) {
        ndarray x = input;
        for (Layer layer : layers) {
            x = layer.forward(x, training);
        }
        return x;
    }

    // From the last layer back to the first one.
    @Override
    public ndarray backward(ndarray gradient) {
        ndarray g = gradient;
        for (int i = layers.length - 1; i >= 0; i--) {
            g = layers[i].backward(g);
        }
        return g;
    }

    @Override
    public List<Parameter> parameters() {
        List<Parameter> all = new ArrayList<>();
        for (Layer layer : layers) {
            all.addAll(layer.parameters());
        }
        return all;
    }

    // Changes the dtype of all numbers in the network, for example to float64 for exact tests.
    public Sequential astype(DType dtype) {
        for (Parameter p : parameters()) {
            p.value = p.value.astype(dtype);
        }
        return this;
    }
}
