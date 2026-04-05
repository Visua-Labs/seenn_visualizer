import * as tf from '@tensorflow/tfjs';
import { UMAP } from 'umap-js';
import { IMAGE_H as IMAGE_H_28, IMAGE_W as IMAGE_W_28, MnistData } from './mnist';
import { FashionMnistData } from './fashion_mnist';
import { IMAGE_H as IMAGE_H_32, IMAGE_W as IMAGE_W_32, CifarData } from './cifar10'; 
/*
Creating the convolutional model

input:
  - rgb: a boolean that indicates if the input images are going to be RGB or grayscale
  - stride: stride for convolutional pass over the image
  - padding: how much same-zero-padding to apply to image before convolution pass
  - kernelSize: the size of kernels used throughout the convolutional layers
  - conv1Filters: the number of filters forthe first convolutional layer
  - conv2Filters: the number of filters forthe second convolutional layer

output:
  - The tensorflow CNN model
*/
export function createConvModel(
  rgb = false,
  stride = 1,
  padding = 0,
  kernelSize = 3,
  conv1Filters = 32,
  conv2Filters = 16,
  dataset = "mnist"
) {
  const model = tf.sequential();
  model.add(tf.layers.zeroPadding2d({
    name: "padding1",
    inputShape: [IMAGE_SIZES[dataset][0], IMAGE_SIZES[dataset][1], rgb? 3 : 1],
    padding: padding
  }))
  model.add(tf.layers.conv2d({
    name: "conv1",
    kernelSize: kernelSize,
    filters: conv1Filters,
    activation: 'relu',
    strides: stride,
  }));
  model.add(tf.layers.maxPooling2d({
    name: "maxpool1",
    poolSize: 2,
    strides: 2
  }));
  model.add(tf.layers.zeroPadding2d({
    padding: padding
  }))
  model.add(tf.layers.conv2d({
    name: "conv2",
    kernelSize: kernelSize,
    filters: conv2Filters,
    activation: 'relu',
    strides: stride
  }));
  model.add(tf.layers.maxPooling2d({
    name: "maxpool2",
    poolSize: 2,
    strides: 2
  }));
  model.add(tf.layers.flatten({}));
  model.add(tf.layers.dense({
    name: "dense1",
    units: 64,
    activation: 'relu'
  }));
  model.add(tf.layers.dense({
    name: "dense2",
    units: 10,
    activation: 'softmax'
  }));
  return model;
}

// Monitoring training resume/pause/stop states
let resumeTraining = null;
let isPaused = false;
let trainingStopped = false;

// Tracking current state of model
let currentModel = null;
let currentMap = null;

const labelColors = {
  0: 0xff6666, // #ff6666
  1: 0xff9944, // #ff9944
  2: 0xeeff44, // #eeff44
  3: 0x66ff44, // #66ff44
  4: 0x44ffaa, // #44ffaa
  5: 0x44ffff, // #44ffff
  6: 0x4499ff, // #4499ff
  7: 0x9944ff, // #9944ff
  8: 0xdd44ff, // #dd44ff
  9: 0xff4499 // #ff4499
};

const IMAGE_SIZES = {
  "mnist": [IMAGE_H_28, IMAGE_W_28],
  "fashion-mnist": [IMAGE_H_28, IMAGE_W_28], 
  "cifar-10": [IMAGE_H_32, IMAGE_W_32],
  "imagenet": [IMAGE_H_32, IMAGE_W_32]
}

/*

*/
function maximalActivationImage(
imageWidht,
imageHeight,
imageDepth,
kernel,
aggregation = "mean"
) {
  // Initializing the 3D effective weights, that will later be aggregated into the activation image
  const effectiveWeights = Array.from({ length: imageHeight }, () => 
    Array.from({ length: imageWidth }, () => 
      Array(imageDepth).fill(0)
    )
  );

  // Simulating convolution and accumulating weights for every pixel
  for (let x = 0; x <= imageHeight - kernel.shape(0); x++) {
    for (let y = 0; y <= imageWidht - kernel.shape(1); y++) {
      for (let kx = 0; kx < kernel.shape(0); kx++) {
        for (let ky = 0; ky < kernel.shape(1); ky++) {
          for (let kz = 0; kz < kernel.shape(2); kz++) {
            effectiveWeights[x+kx, y+ky, kz] += kernel[kx, ky, kz];
          }
        }
      }
    }
  }

  // Binary decision based on the effective weight sum
  for (let x = 0; x < imageHeight; x++) {
    for (let y = 0; y < imageWidth; y++) {
      for (let z = 0; z < imageDepth; z++) {
        if (effectiveWeights[x, y, z] > 0) {
          effectiveWeights[x, y, z] = 1
        }
        else {
          effectiveWeights[x, y, z] = 0
        }
      }
    }
  }

  // Initializing the 2D activation image
  const activationImage = Array.from({ length: imageHeight }, () => 
    Array(imageWidht).fill(0)
  );

  // Some kind of aggregation to get the activation map
  for (let x = 0; x < imageHeight; x++) {
    for (let y = 0; y < imageWidth; y++) {
      if (aggregation == "mean") {
        activationImage[x, y] = effectiveWeights[x, y].mean()
      }
      else if (aggregation == "max") {
        activationImage[x, y] = effectiveWeights[x, y].max()
      }
      else if (aggregation == "min") {
        activationImage[x, y] = effectiveWeights[x, y].min()
      }
      else if (aggregation == "sum") {
        activationImage[x, y] = effectiveWeights[x, y].sum()
      }
    }
  }

  return activationImage;
}

/* */
export function activationOptimization(
  model
) {
  
}

/* 
Getting feature etxtraction part of a model

input:
- model: a model to get feature extractor from

output:
- a feature extractor version of the model (classification model - classification head)
*/
function featureExtractor(
  model
) {
  const featureExtractorModel = tf.model({
      inputs: model.inputs,
      outputs: model.layers[model.layers.length - 2].output
    });

  return featureExtractorModel;
}

/*
Getting the 2D projections of the test embeddings after FC1

input:
- testXs: test data 

output:
- 2D embeddings of the test data
*/
export async function projectTo2D(
  testXs
) {
  // Get predictions
  const featureExtractorModel = featureExtractor(currentModel)
  const featureTensor = tf.tidy(() => 
    {
     return featureExtractorModel.predict(testXs)
    }
);
  const featureArray = await featureTensor.array();
  let embedding = null;

  // UMAP projection for test set
  if (featureArray.length > 1) {
    // Run UMAP to 2D
    const umap = new UMAP({
      nComponents: 2,
      nNeighbors: 20,
      minDist: 0.2
    });
    embedding = umap.fit(featureArray);
    currentMap = umap;
  }
  
  // UMAP projection for user input 
  else {
    embedding = currentMap.transform(featureArray)
  }

  featureTensor.dispose();
  return embedding;
}

/*
Creates a copy of a model

input:
- model: model to be copied

output:
- a copy of the model
*/
async function cloneModel(
  model
) {
  // Serializes the model to a JSON-like object and saving it in memory (RAM)
  const modelArtifacts = await model.save(tf.io.withSaveHandler(async (artifacts) => artifacts));
  
  // Loads the model back as a completely new instance
  const clonedModel = await tf.loadLayersModel(tf.io.fromMemory(modelArtifacts));
  
  return clonedModel;
}

/*
Updates the stop state for the app
*/
export function setStopped(value) {
  trainingStopped = value;
  currentMap = null;
}

/*
Updates the pause state for the app
*/
export function setPaused(value) {
  isPaused = value;
  return currentModel;
}

/* 
Returns a promise that resolves when resumeTraining is called
*/
export function waitForResume() {
  return new Promise((resolve) => {
    resumeTraining = resolve;
  });
}

/* 
Resolves the promise to continue training if resumeTraining is not null
*/
export function resume() {
  if (resumeTraining) {
    resumeTraining();
    resumeTraining = null;
  }
}

/*
Training the model

input:
- data: the data we are using to train the model
- model: the model we are going to train
- onBatchUpdate: callback function to update logs/plots for training loss and accuracy every certain amount of batches
- onEpochUpdate: callback function to update logs/plots for validation loss and accuracy every epoch

output:
- There's no output, the model is just trained
*/
async function train(
  data,
  model,
  onBatchUpdate,
  onEpochUpdate,
) {
  // Configuring model's optimization strategy and which values to track
  const optimizer = 'rmsprop';
  model.compile({
    optimizer,
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });

  // Getting train and test data
  const trainData = data.getTrainData();
  const testData = data.getTestData();

  // Data parameters for training
  // The batch size is set to be smaller for rgb data
  let batchSize;
  if (model.layers[1].inputSpec[0].axes[3] == 1){
    batchSize = 320;
  } else {
    batchSize = 128;
  }
  const validationSplit = 0.1;
  const trainEpochs = 10;

  const totalNumBatches = Math.ceil(trainData.xs.shape[0] * (1 - validationSplit) / batchSize) * trainEpochs;

  // During the long-running fit call, we include callbacks so that we can track loss and accuracy values and plot them interactively
  let valAcc;
  let trainBatchCount = 0;
  await model.fit(trainData.xs, trainData.labels, {
    batchSize,
    validationSplit,
    epochs: trainEpochs,
    callbacks: {
      // Computations at the end of a batch
      onBatchEnd: async (batch, logs) => {
        // Stopping model training if it has been stopped in the interface
        if (trainingStopped === true) {
          model.stopTraining = true;
          return;
        }

        // Pausing training if it has been paused in the interface
        if (isPaused) {
          await waitForResume();
        }

        // Accumulating batches through epochs and updating interface logs/plots if a certain amount of batches has been processed
        trainBatchCount++;
        if (onBatchUpdate && batch % 15 === 0) {
          currentModel = await cloneModel(model);
          onBatchUpdate(trainBatchCount, logs.loss, logs.acc);
        }
        await tf.nextFrame();
      },

      // Computations at the end of an epoch
      onEpochEnd: async (epoch, logs) => {
        // console.log(testData.xs.gather(0).arraySync())
        // Test set evaluation and projection
        const testResult = model.evaluate(testData.xs, testData.labels);
        const testAccPercent = testResult[1].dataSync()[0] * 100;
        
        const testPrediction = tf.tidy(() => {
          return model.predict(testData.xs)
        });
        // const testResults = await testPrediction.array();

        const embedding2D = await projectTo2D(testData.xs);

        // Updating interface logs/plots at the end of an epoch
        if (onEpochUpdate && !trainingStopped) {
          const labelTensor = testData.labels.argMax(1);
          const labels = labelTensor.dataSync();
          labelTensor.dispose();

          const points = embedding2D.map((e, i) => ({
            id: i,
            x: e[0],
            y: e[1],
            label: labels[i],
            imageSrc: testData.xs.gather(i),
            imageSrcUrl: "",
            color: labelColors[labels[i]],
            radius: 6
          }));
          onEpochUpdate(trainBatchCount, logs.val_loss, logs.val_acc, points);
        }
        testPrediction.dispose()
        testResult.forEach(t => t.dispose());
        await tf.nextFrame();
      }
    }
  });

}

/*
Loads the data, trains the model and plots the loss and accuracy values in the page as training progresses

input:
- onBatchUpdate: callback function to update logs/plots for training loss and accuracy every certain amount of batches
- onEpochUpdate: callback function to update logs/plots for validation loss and accuracy every epoch 
- rgb: a boolean that indicates if the input images are going to be RGB or grayscale
- stride: stride for the convolutional pass over the image
- padding: how much same-zero-padding to apply to image before convolution pass
- kernelSize: the size of kernels used throughout the convolutional layers
- conv1Filters: the number of filters forthe first convolutional layer
- conv2Filters: the number of filters forthe second convolutional layer
- dataset: the dataset to be used for training and visualization

output:
- It doesn't have an output, just initializes variables and starts training
*/
export async function startTraining(
  onBatchUpdate, 
  onEpochUpdate,
  rgb,
  stride,
  padding,
  kernelSize,
  conv1Filters,
  conv2Filters,
  dataset,
) {
  // Initializing model training tracking variables
  trainingStopped = false;
  isPaused = false;
  resumeTraining = null;

  // Getting tensorflow WebGL backend
  await tf.ready();
  tf.getBackend("webgl")
  
  // Getting data
  let data;
  if (dataset == "mnist"){
    data = new MnistData();
  } else if (dataset == "fashion-mnist"){
    data = new FashionMnistData();
  } else {
    data = new CifarData();
  }
  await data.load();
  console.log(data)
  // Creating model
  const model = createConvModel(
    rgb,
    stride,
    padding,
    kernelSize,
    conv1Filters,
    conv2Filters,
    dataset
  );

  // Starting training
  await train(
    data,
    model,
    onBatchUpdate,
    onEpochUpdate
  );
}