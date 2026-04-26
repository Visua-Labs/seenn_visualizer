import * as tf from '@tensorflow/tfjs';

// Defining helper variables to extract and split images properly
export const IMAGE_H = 28;
export const IMAGE_W = 28;
const IMAGE_CHANNELS = 1;
const IMAGE_SIZE = IMAGE_H * IMAGE_W * IMAGE_CHANNELS;
const NUM_CLASSES = 10;
const NUM_TRAIN_ELEMENTS = 18224; 
const NUM_TEST_ELEMENTS = 500;
const NUM_DATASET_ELEMENTS = NUM_TRAIN_ELEMENTS + NUM_TEST_ELEMENTS;

const NOT_MNIST_IMAGES_PATH = '/notMNIST_small/images.bin';
const NOT_MNIST_LABELS_PATH = '/notMNIST_small/labels.bin';

export const NOT_MNIST_LABELS = [
  'A', 'B', 'C', 'D', 'E', 
  'F', 'G', 'H', 'I', 'J'
]

/*
  A class that fetches the notMNIST datasets in bytes and provides data as TensorFlow Tensors
*/
export class NotMNISTData {
  // Empty constructor
  constructor() {}

  // Method that loads the notMNIST data and splits them into train/test sets
  async load() {
    
    const imageRequest = fetch(NOT_MNIST_IMAGES_PATH);
    const labelsRequest = fetch(NOT_MNIST_LABELS_PATH)
    
    const [imgResponse, labelsResponse] = await Promise.all([
      imageRequest,
      labelsRequest
    ]);
    const [imgBuffer, labelsBuffer] = await Promise.all([
      imgResponse.arrayBuffer(),
      labelsResponse.arrayBuffer(),
    ]);

    this.datasetImages = new Float32Array(imgBuffer);

    const labels = new Uint8Array(NUM_DATASET_ELEMENTS * NUM_CLASSES);
    const labelsArray = new Uint8Array(labelsBuffer);

    labelsArray.forEach((l, i) => {
      labels[i * NUM_CLASSES + l] = 1;
    });
    this.datasetLabels = labels;

    // Slice into train / test sets
    this.trainImages = this.datasetImages.slice(0, IMAGE_SIZE * NUM_TRAIN_ELEMENTS);
    this.testImages = this.datasetImages.slice(IMAGE_SIZE * NUM_TRAIN_ELEMENTS);

    this.trainLabels = this.datasetLabels.slice(0, NUM_CLASSES * NUM_TRAIN_ELEMENTS);
    this.testLabels = this.datasetLabels.slice(NUM_CLASSES * NUM_TRAIN_ELEMENTS);
  }

  // Get all training data as a data tensor and a labels tensor. It returns a datatensor of shape [numTrainExamples, 32, 32, 3] and a labels tensor of shape [numTrainExamples, 10]
  getTrainData() {
    const xs = tf.tensor4d(
      this.trainImages,
      [this.trainImages.length / IMAGE_SIZE, IMAGE_H, IMAGE_W, IMAGE_CHANNELS]
    );
    const labels = tf.tensor2d(
      this.trainLabels,
      [this.trainLabels.length / NUM_CLASSES, NUM_CLASSES]
    );
    return { xs, labels };
  }

  // Get all test data as a data tensor and a labels tensor. It returns a datatensor of shape [numTestExamples, 32, 32, 3] and a labels tensor of shape [numTrainExamples, 10]
  getTestData() {
    const xs = tf.tensor4d(
      this.testImages,
      [this.testImages.length / IMAGE_SIZE, IMAGE_H, IMAGE_W, IMAGE_CHANNELS]
    );
    const labels = tf.tensor2d(
      this.testLabels,
      [this.testLabels.length / NUM_CLASSES, NUM_CLASSES]
    );
    return { xs, labels };
  }

  // A function that applies random rotation and translation to an image. 
  augmentImage(image) {
    return tf.tidy(() => {
      // Rotation parameters
      const angle = (Math.random() * 20 - 10) * Math.PI / 180;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);

      // Translation parameters
      const cx = IMAGE_W/2, cy = IMAGE_H/2;
      const dx = Math.floor(Math.random() * IMAGE_W / 2) - IMAGE_W/4;
      const dy = Math.floor(Math.random() * IMAGE_H / 2) - IMAGE_H/4;

      // Scaling parameters
      const minScale = 1.0;
      const maxScale = 2.0;
      const s = Math.random() * (maxScale - minScale) + minScale;
      
      // Combined inverse affine matrix: rotation + translation + scalingin one pass
      const transformMatrix = [
        s * cos,  s * sin, (cx - s * (cx * cos + cy * sin)) - dx,
        s * (-sin),  s * cos, (cy + s * (cx * sin - cy * cos)) - dy,
        0, 0
      ];

      const x = tf.image.transform(
        image,
        tf.tensor2d([transformMatrix], [1, 8]),
        'bilinear',
        'constant',
        0,
        [IMAGE_H, IMAGE_W]
      );

      // x of shape [IMAGE_H, IMAGE_W, 1]
      return x.squeeze([0]);
    });
  }

  // The function to get the training dataset and apply the augmentation to each image. It returns a tf.data.Dataset object that loads batches of augmented images and their corresponding labels.
  getTrainDataset(batchSize = 128) {
    const { xs, labels } = this.getTrainData();
    const numSamples = xs.shape[0];

    const self = this;

    // A generator function that yields one augmented image with a label at a time.
    const ds = tf.data.generator(function* () {
      for (let i = 0; i < numSamples; i++) {
        const image = tf.tidy(() => xs.slice([i, 0, 0, 0], [1, IMAGE_H, IMAGE_W, 1]));
        const label = tf.tidy(() => labels.slice([i, 0], [1, NUM_CLASSES]).squeeze([0]));

        const aug = self.augmentImage(image);
        image.dispose();

        yield {
          xs: aug,
          ys: label
        };
      }
    });

    return ds
      .shuffle(1000)
      .batch(batchSize)
      .prefetch(1);
  }

  // The function to get the test dataset.
  getTestDataset(batchSize = 128) {
    const { xs, labels } = this.getTestData();

    const xsDataset = tf.data.array(xs.unstack());
    const labelsDataset = tf.data.array(labels.unstack());

    return tf.data.zip({xs: xsDataset, ys: labelsDataset})
      .shuffle(1000)
      .batch(batchSize)
      .prefetch(1);
  }
}