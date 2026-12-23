package mnist;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.zip.GZIPOutputStream;
import numja.CoreJa;
import numja.ndarray;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

// Uses tiny files in the MNIST format, so these tests need no download.
class MnistTest {
    @TempDir
    Path folder;

    @BeforeEach
    void writeSmallFiles() throws IOException {
        writeImages("train-images-idx3-ubyte.gz", 3, 10);
        writeLabels("train-labels-idx1-ubyte.gz", 1, 1, 1);
        writeImages("t10k-images-idx3-ubyte.gz", 2, 255);
        writeLabels("t10k-labels-idx1-ubyte.gz", 7, 4);
    }

    @Test
    void loadTestReadsTheTestFilesAndNotTheTrainingFiles() throws IOException {
        MnistData test = MnistData.loadTest(folder);
        assertEquals(2, test.size());
        assertEquals(7, test.label(0));
        assertEquals(4, test.label(1));
        assertEquals(3, MnistData.loadTrain(folder).size());
    }

    @Test
    void pixelsAreScaledToZeroToOneAndLabelsBecomeOneHot() throws IOException {
        MnistData test = MnistData.loadTest(folder);
        assertEquals(1.0, test.images(test.indexes(), 0, 2).get(1, 783));
        ndarray targets = test.targets(test.indexes(), 0, 2);
        assertEquals(1.0, targets.get(0, 7));
        assertEquals(1.0, targets.get(1, 4));
        assertEquals(2.0, targets.sum().item());
    }

    @Test
    void countCorrectComparesPredictionsWithTheLabels() throws IOException {
        CoreJa model = new CoreJa(MnistData.PIXELS, 4, MnistData.CLASSES);
        model.b2.set(0, 7, 1e6); // this model always answers 7
        assertEquals(1, EvaluateMnist.countCorrect(model, MnistData.loadTest(folder)));
    }

    @Test
    void wrongFileTypeGivesAnError() throws IOException {
        writeLabels("t10k-images-idx3-ubyte.gz", 1);
        assertThrows(IOException.class, () -> MnistData.loadTest(folder));
    }

    private void writeImages(String name, int count, int pixel) throws IOException {
        try (DataOutputStream out = create(name)) {
            out.writeInt(2051);
            out.writeInt(count);
            out.writeInt(28);
            out.writeInt(28);
            for (int i = 0; i < count * MnistData.PIXELS; i++) {
                out.writeByte(pixel);
            }
        }
    }

    private void writeLabels(String name, int... labels) throws IOException {
        try (DataOutputStream out = create(name)) {
            out.writeInt(2049);
            out.writeInt(labels.length);
            for (int label : labels) {
                out.writeByte(label);
            }
        }
    }

    private DataOutputStream create(String name) throws IOException {
        return new DataOutputStream(new GZIPOutputStream(Files.newOutputStream(folder.resolve(name))));
    }
}
