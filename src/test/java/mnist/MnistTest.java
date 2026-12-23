package mnist;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.zip.GZIPOutputStream;
import numja.nn.Dataset;
import numja.np;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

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
        assertTrue(np.arrayEqual(np.array(7, 4), MnistData.loadTest(folder).y));
        assertTrue(np.arrayEqual(np.array(1, 1, 1), MnistData.loadTrain(folder).y));
    }

    @Test
    void pixelsAreScaledToZeroToOne() throws IOException {
        Dataset test = MnistData.loadTest(folder);
        assertArrayEquals(new int[] {2, 784}, test.x.shape());
        assertEquals(np.float32, test.x.dtype());
        assertEquals(1.0, test.x.min().item());
        assertEquals(10 / 255.0, MnistData.loadTrain(folder).x.max().item(), 1e-7);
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

    @Test
    void distortChangesTheImagesButNotTheLabels() throws IOException {
        Dataset data = MnistData.loadTrain(folder);
        Dataset distorted = Distort.apply(data, 1);
        assertTrue(np.arrayEqual(data.y, distorted.y));
        assertArrayEquals(data.x.shape(), distorted.x.shape());
        assertTrue(np.arrayEqual(distorted.x, Distort.apply(data, 1).x));
        assertTrue(!np.arrayEqual(data.x, distorted.x));
    }
}
