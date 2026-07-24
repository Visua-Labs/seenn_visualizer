import * as tf from '@tensorflow/tfjs';

// Defining helper variables to extract and split images properly
export const IMAGE_H = 28;
export const IMAGE_W = 28;
const IMAGE_SIZE = IMAGE_H * IMAGE_W;

const NUM_CLASSES = 10;
const NUM_DATASET_ELEMENTS = 70000;
const NUM_TRAIN_ELEMENTS_FULL = 69500;

const FASHION_MNIST_IMAGES_SPRITE_PATH =
    'https://storage.googleapis.com/learnjs-data/model-builder/fashion_mnist_images.png';
const FASHION_MNIST_LABELS_PATH =
    'https://storage.googleapis.com/learnjs-data/model-builder/fashion_mnist_labels_uint8';

export const FASHION_LABELS = [
  'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
  'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
];

/*
 A class that fetches the sprited Fashion-MNIST dataset and provide data as TensorFlow Tensors
*/
export class FashionMnistData {
  // Empty constructor
  constructor() {}

  // Method to load Fashion-MNIST sprited image
  async load(validationSplit = 0.1) {
    const img = new Image();
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');

    // Creating promise for loading the big sprite into memory
    const imgRequest = new Promise((resolve, reject) => {
      img.crossOrigin = '';
      img.src = FASHION_MNIST_IMAGES_SPRITE_PATH;

      img.onload = () => {
        img.width = img.naturalWidth;
        img.height = img.naturalHeight;

        // Creating memory space for the entire dataset. The number 4 is used because we are readingg the images as Float32 arrays, and Float32 uses 4 bytes of memory each
        const datasetBytesBuffer = new ArrayBuffer(NUM_DATASET_ELEMENTS * IMAGE_SIZE * 4);

        // Reading the sprite images in chunks
        const chunkSize = 5000;
        canvas.width = img.width;
        canvas.height = chunkSize;

        for (let i = 0; i < NUM_DATASET_ELEMENTS / chunkSize; i++) {
          
          // Choosing the chunk of datasetBytesBuffer where we are putting the data 
          const datasetBytesView = new Float32Array(datasetBytesBuffer, i * IMAGE_SIZE * chunkSize * 4, IMAGE_SIZE * chunkSize);
          
          // Drawing images on canvas so we can extract pixels in javascript. This function lets us split the image to draw only what is necessary for the chunk. We use the img, always start horizontally on 0 and vertically we start on i*chunkSize. The clip is img.width wide and chunkSize tall. We past it on canvas at position 0, 0, always drawing on top of what was there before and we keep the same dimensions and aspect ratio of the original chunk, so we paint it on canvas that is img.width wide and chunkSize tall
          ctx.drawImage(img, 0, i * chunkSize, img.width, chunkSize, 0, 0, img.width, chunkSize);
          const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

          // imageData is a flatten array with the pixels from the canvas and, since the image is grayscale, all channels hold an equal value so we just choose one channel (red) to read
          for (let j = 0; j < imageData.data.length / 4; j++) {
            datasetBytesView[j] = imageData.data[j * 4] / 255;
          }
        }
        
        // Passing the dataset as a Float32 array to thea actual object
        this.datasetImages = new Float32Array(datasetBytesBuffer);

        resolve();
      };
    });

    // Actually fetching images and labels
    const labelsRequest = fetch(FASHION_MNIST_LABELS_PATH);
    const [_, labelsResponse] = await Promise.all([imgRequest, labelsRequest]);

    // Creating the labels' dataset
    this.datasetLabels = new Uint8Array(await labelsResponse.arrayBuffer());

    // Compute the number of val elements and test elements based on the validation split
    const numValElements = Math.floor(NUM_TRAIN_ELEMENTS_FULL * validationSplit);
    const numTrainElements = NUM_TRAIN_ELEMENTS_FULL - numValElements;

    // Create an array of indices from 0 to NUM_TRAIN_ELEMENTS_FULL - 1 to store the order of data points after shuffling.
    const indices = new Uint32Array(NUM_TRAIN_ELEMENTS_FULL);
    for (let i = 0; i < NUM_TRAIN_ELEMENTS_FULL; i++) {
      indices[i] = i;
    }

    // Shuffle indices of the train split
    for (let i = NUM_TRAIN_ELEMENTS_FULL - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }

    // Slicing the the images and labels into train and test sets
    this.trainImages = new Float32Array(numTrainElements * IMAGE_SIZE);
    this.trainLabels = new Uint8Array(numTrainElements * NUM_CLASSES);
    this.valImages = new Float32Array(numValElements * IMAGE_SIZE);
    this.valLabels = new Uint8Array(numValElements * NUM_CLASSES);

    // Populate the train and val sets with data corresponding to the shuffled indices
    // The first numTrainElements shuffled indices correspond to the train set, and the rest correspond to the val set
    for (let i = 0; i < NUM_TRAIN_ELEMENTS_FULL; i++) {
      const sourceIdx = indices[i];
      const isVal = i >= numTrainElements;

      // The new index of the given datapoint in the target data array (train or val)
      // Since the val set is filled after train set, we need to subtract numTrainElements from the index to get the correct index in the val arrays
      const targetIdx = isVal ? i - numTrainElements : i;
      
      // Get the target image and label arrays (train or val) based on the isVal boolean
      const targetImg = isVal ? this.valImages : this.trainImages;
      const targetLab = isVal ? this.valLabels : this.trainLabels;

      // Fill the target image and label arrays with data from the source dataset arrays based on the shuffled index
      targetImg.set(
        this.datasetImages.subarray(sourceIdx * IMAGE_SIZE, (sourceIdx + 1) * IMAGE_SIZE),
        targetIdx * IMAGE_SIZE
      );
      targetLab.set(
        this.datasetLabels.subarray(sourceIdx * NUM_CLASSES, (sourceIdx + 1) * NUM_CLASSES),
        targetIdx * NUM_CLASSES
      );
    }

    // Slicing the the images and labels into train and test sets
    this.testImages = this.datasetImages.slice(IMAGE_SIZE * NUM_TRAIN_ELEMENTS_FULL);
    this.testLabels = this.datasetLabels.slice(NUM_CLASSES * NUM_TRAIN_ELEMENTS_FULL);

    // The full raw dataset has now been split into train/val/test - release it rather than
    // holding both the full copy and the split copies (each of these is tens to hundreds of MB)
    this.datasetImages = null;
    this.datasetLabels = null;
  }

  // Get all training data as a data tensor and a labels tensor. It returns a datatensor of shape [numTrainElements, 28, 28, 1] and a labels tensor of shape [numTrainElements, 10]
  getTrainData() {
    const xs = tf.tensor4d(
      this.trainImages,
      [this.trainImages.length / IMAGE_SIZE, IMAGE_H, IMAGE_W, 1]
    );
    const labels = tf.tensor2d(
      this.trainLabels,
      [this.trainLabels.length / NUM_CLASSES, NUM_CLASSES]
    );
    this._trainXs = xs;
    this._trainLabels = labels;
    // The raw arrays are now copied into the tensors above - release the redundant JS-heap copy
    this.trainImages = null;
    this.trainLabels = null;
    return {xs, labels};
  }

  // Get all validation data as a data tensor and a labels tensor. It returns a datatensor of shape [numValElements, 28, 28, 1] and a labels tensor of shape [numValElements, 10]
  getValData() {
      const xs = tf.tensor4d(
        this.valImages,
        [this.valImages.length / IMAGE_SIZE, IMAGE_H, IMAGE_W, 1]
      );
      const labels = tf.tensor2d(
        this.valLabels,
        [this.valLabels.length / NUM_CLASSES, NUM_CLASSES]
      );
      this._valXs = xs;
      this._valLabels = labels;
      this.valImages = null;
      this.valLabels = null;
      return {xs, labels};
    }

  // Get all test data as a data tensor and a labels tensor. It returns a datatensor of shape [numTestExamples, 28, 28, 1] and a labels tensor of shape [numTestExamples, 10]
  getTestData() {
    const xs = tf.tensor4d(
      this.testImages,
      [this.testImages.length / IMAGE_SIZE, IMAGE_H, IMAGE_W, 1]
    );
    const labels = tf.tensor2d(
      this.testLabels,
      [this.testLabels.length / NUM_CLASSES, NUM_CLASSES]
    );
    this._testXs = xs;
    this._testLabels = labels;
    this.testImages = null;
    this.testLabels = null;
    return {xs, labels};
  }

  // Disposes all full-dataset tensors created by getTrainData/getValData/getTestData
  dispose() {
    [this._trainXs, this._trainLabels, this._valXs, this._valLabels, this._testXs, this._testLabels]
      .forEach(t => t?.dispose());
    this._trainXs = this._trainLabels = this._valXs = this._valLabels = this._testXs = this._testLabels = null;
  }

  // A function that applies random rotation and translation to an image. 
  augmentImage(image) {
    return tf.tidy(() => {
      // Rotation parameters
      const angle = (Math.random() * 40 - 20) * Math.PI / 180;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);

      // Translation parameters
      const cx = IMAGE_W/2, cy = IMAGE_H/2;
      const dx = Math.floor(Math.random() * IMAGE_W / 2) - IMAGE_W/4;
      const dy = Math.floor(Math.random() * IMAGE_H / 2) - IMAGE_H/4;

      // Scaling parameters
      // Scaling parameters
      const minScale = 1.0;
      const maxScale = 1.5;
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

  // The function to get the validation dataset.
  getValDataset(batchSize = 128) {
      const { xs, labels } = this.getValData();
  
      const xsDataset = tf.data.array(xs.unstack());
      const labelsDataset = tf.data.array(labels.unstack());
      
      return tf.data.zip({xs: xsDataset, ys: labelsDataset})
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