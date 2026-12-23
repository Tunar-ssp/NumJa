package numja.nn;

import numja.ndarray;

public class Parameter {
    public final String name;
    public ndarray value;
    public ndarray gradient; //how the loss changes when value changes, set by backward()
    final boolean trainable; //false for numbers that are saved but not learned

    Parameter(String name, ndarray value, boolean trainable) {
        this.name = name;
        this.value = value;
        this.trainable = trainable;
    }
}
