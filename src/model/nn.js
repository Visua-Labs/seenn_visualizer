import * as tf from '@tensorflow/tfjs';
import { UMAP } from 'umap-js';
import { IMAGE_H as IMAGE_H_28, IMAGE_W as IMAGE_W_28, MnistData } from './mnist';
import { FashionMnistData } from './fashion_mnist';
import { IMAGE_H as IMAGE_H_32, IMAGE_W as IMAGE_W_32, CifarData } from './cifar10'; 
import { NotMNISTData } from './notMNIST'; 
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
  conv1Filters = 4,
  conv2Filters = 8,
  conv3Filters = 8,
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
    kernelInitializer: 'randomUniform',
    biasInitializer: 'zeros',
    // kernelRegularizer: tf.regularizers.l2({ l2: 0.001 }),
  }));
  // model.add(tf.layers.maxPooling2d({
  //   name: "maxpool1",
  //   poolSize: 2,
  //   strides: 2
  // }));
  model.add(tf.layers.zeroPadding2d({
    padding: padding
  }))
  model.add(tf.layers.conv2d({
    name: "conv2",
    kernelSize: kernelSize,
    filters: conv2Filters,
    activation: 'relu',
    strides: stride,
    // kernelInitializer: 'heUniform',
    kernelInitializer: 'randomUniform',
    biasInitializer: 'zeros',
  }));
  // model.add(tf.layers.maxPooling2d({
  //   name: "maxpool2",
  //   poolSize: 2,
  //   strides: 2
  // }));
  model.add(tf.layers.zeroPadding2d({
    padding: padding
  }))
  model.add(tf.layers.conv2d({
    name: "conv3",
    kernelSize: kernelSize,
    filters: conv3Filters,
    activation: 'relu',
    strides: stride,
    // kernelInitializer: 'heUniform',
    kernelInitializer: 'randomUniform',
    biasInitializer: 'zeros',
    // kernelRegularizer: tf.regularizers.l2({ l2: 0.001 })
  }));
  model.add(tf.layers.flatten({}));
  model.add(tf.layers.dense({
    name: "dense1",
    units: 64,
    activation: 'relu',
    kernelInitializer: 'heUniform',
    biasInitializer: 'zeros'
  }));
  model.add(tf.layers.dense({
    name: "dense2",
    units: 10,
    activation: 'softmax',
    kernelInitializer: 'heUniform',
    biasInitializer: 'zeros'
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
let pinnedModel = null;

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
  "notMNIST": [IMAGE_H_28, IMAGE_W_28]
}

/*
(Yet another) function to compute the patterns captured by each kernel in each convolutional layer.

inputs: 
- kernel: all the kernels of the layer we are computing captured patterns for.
- layerAggregation: when the kernels for the first layer have prevInChannels > 1, we need to aggregate them. This variable to select how we are going to compute this aggregation.

outputs:
- output: a tensor of size [k, k, currOutChannels] containing the result of the aggregated different filters of the current layer. The idea is to understand the mean information of each kernel of the current layer.
*/
function kernelInterpretation(
  kernel,
  layerAggregation = "mean"
) {
  return tf.tidy(() => {
    let output = kernel;

    // Use the maximum value along prevInChannels for the first layer when there are multiple input channels (max of R,G,B channels for CIFAR)
    if (layerAggregation == "mean") {
      output = output.mean(2);
    }
    else if (layerAggregation == "max") {
      output = output.max(2);
    }
    
    // Normalize the final combined patches to [0, 1] range for visualization
    const minVal = output.min();
    const maxVal = output.max();
    const range = tf.maximum(tf.abs(minVal), tf.abs(maxVal));

    return output.add(range).div(range.add(range));
    
  });
}

/*
A function to compute the patterns captured by each kernel in each convolutional layer.

inputs: 
- kernel: all the kernels of the layer we are computing captured patterns for.
- previousFilters: the filter for the previous layer (if any) to be convolved by the kernels of the current layer.
- firstLayerAggregation: when the kernels for the first layer have prevInChannels > 1, we need to aggregate them. This variable to select how we are going to compute this aggregation.

outputs:
- output: a tensor of size [k, k, currOutChannels] containing the result of the aggregated -> stacked -> relu-ed kernels from the previous layer convolved by all the different filters of the current layer. The idea is to understand how each kernel of the current layer combines information from maximal image patches of the previous layer (the previous kernels themselves).
*/
function maximalActivationKernel(
  kernel,
  previousFilters = null,
  firstLayerAggregation = "mean"
) {
  return tf.tidy(() => {
    let output = kernel;

    if (previousFilters) {
      // Pass ReLU on the previous filters to simulate the activation
      let activatedPrev = tf.relu(previousFilters);

      // Reshape activatedPrev to [1, k, k, prevOutChannels] so it can broadcast correctly when we slide the current kernel
      activatedPrev = activatedPrev.expandDims(0);

      // Sliding kernel over maximal-relued activations of previous layer
      output = tf.conv2d(activatedPrev, kernel, 1, 'same');
      output = output.squeeze(0);
    }

    // Use the maximum value along prevInChannels for the first layer when there are multiple input channels (max of R,G,B channels for CIFAR)
    else {
      if (firstLayerAggregation == "mean") {
        output = output.mean(2);
      }
      else if (firstLayerAggregation == "max") {
        output = output.max(2);
      }
    }
    
    // Normalize the final combined patches to [0, 1] range for visualization
    const minVal = output.min();
    const maxVal = output.max();
    const range = tf.maximum(tf.abs(minVal), tf.abs(maxVal));

    return output.add(range).div(range.add(range));
    
  });
}

/*
The function to compute the maximal activation image for each of the filters in a convolutional layer. The maximal activation image is the image that would maximize the activation of a filter if it was passed through a convolutional layer with that filter as kernel.

inputs: 
- imageHeight: the height of the input image
- imageWidth: the width of the input image
- kernel: the weights learned by the convolution layer for which we want to compute the maximal activation image
- aggregation: the aggregation method to combine the computed maximal activation images over the input channel of the convolutional layer

outputs:
- activationImage: a tf.Tensor of shape [imageHeight, imageWidth, kFilters] where each channel corresponds to the maximal activation image for a filter in the convolutional layer
*/
function maximalActivationImage(
imageHeight,
imageWidth,
kernel,
aggregation = "mean"
) {
  return tf.tidy(() => {
    // Extracting useful dimensions
    const [kHeight, kWidth, kInDepth, kFilters] = kernel.shape;
    const outHeight = imageHeight - kHeight + 1;
    const outWidth = imageWidth - kWidth + 1;
    
    // Creating an all-ones tensor [batch, height, width, channels] representing the valid sliding window positions. We just need one channel here because we are doing a transpose convolution, so all weights in the kernel are going to be multiplied (and later summed) by this single value
    const onesInput = tf.ones([1, outHeight, outWidth, 1]);

    // Since we are going to use the same all-ones image to compute the maximal activation image for all filters, we reshape the kernel to have 1 input channel and kInDepth * kFilters output channels - a shape requirement of the transpose convolution [height, width, outChannels, inChannels]
    const reshapedKernel = kernel.reshape([kHeight, kWidth, kInDepth * kFilters, 1]);

    // Transposed convolution to do overlap accumulation of weights
    const transposedConv = tf.conv2dTranspose(onesInput, reshapedKernel, [1, imageHeight, imageWidth, kInDepth * kFilters], 1, 'valid');

    // Reshaping back the expected 4D layout [imageHeight, imageWidth, imageDepth, kFilters]
    let effectiveWeights = transposedConv.reshape([imageHeight, imageWidth, kInDepth, kFilters]);

    // Binary decision for maximial kernel activation based on effective weight sum
    effectiveWeights = effectiveWeights.greater(0).cast('float32');

    // Aggregation of the obtained maps over channels to get to a final maximally activated filter. Aggregation happens on axis 2 because axis 3 represents the different filter of a conv layer
    let activationImage;
    switch (aggregation) {
      case "mean":
        activationImage = effectiveWeights.mean(2);
        break;
      case "max":
        activationImage = effectiveWeights.max(2);
        break;
      case "min":
        activationImage = effectiveWeights.min(2);
        break;
      case "sum":
        activationImage = effectiveWeights.sum(2);
        const maxVal = activationImage.max([0, 1]);
        activationImage = activationImage.div(maxVal);
        break;
    }

    // Returning a tf.Tensor of shape [imageHeight, imageWidth, kFilters]
    return activationImage;
  });
}

/*
Generates the maximal activation image for every filter in every convolutional layer.

inputs:
- model: the model for which we get the convolutional layers' weights (kernels).

outputs:
- An array of maximial acitvation images.
*/
export function activationOptimization(
  model
) {
  const conv1Weights = model.getLayer("conv1").getWeights()[0];
  const conv2Weights = model.getLayer("conv2").getWeights()[0];
  const conv3Weights = model.getLayer("conv3").getWeights()[0];

  // const imgHeight = model.inputs[0].shape[1];
  // const imgWidth = model.inputs[0].shape[2];
  
  // const conv1ActivationImage = maximalActivationImage(
  //   imgHeight,
  //   imgWidth,
  //   conv1Weights,
  //   "mean"
  // );
  
  // const conv2ActivationImage = maximalActivationImage(
  //   conv1ActivationImage.shape[0],
  //   conv1ActivationImage.shape[1],
  //   conv2Weights,
  //   "mean"
  // );

  // const conv1ActivationKernels = maximalActivationKernel(
  //   conv1Weights,
  // );
  
  // const conv2ActivationKernels = maximalActivationKernel(
  //   conv2Weights,
  //   conv1ActivationKernels
  // );

  // const conv3ActivationKernels = maximalActivationKernel(
  //   conv3Weights,
  //   conv2ActivationKernels
  // );

  // tf.tidy protects every tensor in the returned array from disposal while cleaning up
  // everything else created in here - notably the pre-expandDims kernelInterpretation results,
  // which expandDims() doesn't consume (it returns a new tensor and leaves the original
  // allocated), so without this wrapper they leaked on every call
  return tf.tidy(() => {
    const conv1KernelInterpretations = kernelInterpretation(
      conv1Weights,
    );
    const conv2KernelInterpretations = kernelInterpretation(
      conv2Weights,
    );
    const conv3KernelInterpretations = kernelInterpretation(
      conv3Weights,
    );

    return [conv1KernelInterpretations.expandDims(0), conv2KernelInterpretations.expandDims(0), conv3KernelInterpretations.expandDims(0)];
  });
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
Reports whether the current/last training run was explicitly stopped (as opposed to finishing
all epochs on its own).
*/
export function isTrainingStopped() {
  return trainingStopped;
}

/*
Updates the pause state for the app. When pausing, pins the current model snapshot so the
training loop won't dispose it while the UI is still displaying it. Disposal of any
previously-pinned-and-superseded snapshot is the caller's job via releaseModel, to avoid disposing
an object the UI might still hold a raw reference to.
*/
export function setPaused(value) {
  isPaused = value;
  if (value) {
    pinnedModel = currentModel;
  }
  return currentModel;
}

/*
Disposes a model the UI is done displaying (a paused snapshot or the final trained model handed
back by startTraining), and clears our own bookkeeping if it was still pointing at that same
object - so a later internal cleanup never touches an already-disposed model. Safe to call with
any model, including ones this module never tracked.
*/
export function releaseModel(m) {
  if (!m) return;
  if (m === pinnedModel) pinnedModel = null;
  if (m === currentModel) currentModel = null;
  m.dispose();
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
  const learningRate = 0.005;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const epsilon = null;
  const decay = 0.0001;
  const optimizer = tf.train.adamax(learningRate, beta1, beta2, epsilon, decay);
  model.compile({
    optimizer,
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });
  // Computing general activations for interpretability pipeline one time before training effectively starts
  const initialMaxActivations = activationOptimization(model);
  onBatchUpdate(0, Infinity, Infinity, initialMaxActivations);

  // Data parameters for training
  const batchSize = 128;
  const trainEpochs = 20;

  // Getting test data for rpojecting on the latent space
  const testData = data.getTestData();

  // Getting the training dataset with random augmentations applied to each image. It returns a tf.data.Dataset object that loads batches of augmented images and their corresponding labels.
  const trainDs = data.getTrainDataset(batchSize);
  const valDs = data.getValDataset(batchSize);

  // During the long-running fit call, we include callbacks so that we can track loss and accuracy values and plot them interactively
  let trainBatchCount = 0;
  try {
    await model.fitDataset(trainDs, {
      validationData: valDs,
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
            // Cloning the model first, then swapping the reference, then disposing the old one -
            // this order guarantees currentModel never points at an already-disposed model
            // (projectTo2D reads it live for the canvas-drawing preview)
            const newSnapshot = await cloneModel(model);
            const oldModel = currentModel;
            currentModel = newSnapshot;
            if (oldModel && oldModel !== pinnedModel) {
              oldModel.dispose();
            }

            // Computing general activations for interpretability pipeline during training
            const maxActivations = activationOptimization(model);
            onBatchUpdate(trainBatchCount, logs.loss, logs.acc, maxActivations);
          }
          await tf.nextFrame();
        },

        // Computations at the end of an epoch
        onEpochEnd: async (epoch, logs) => {
          // Test set evaluation and projection
          // const testResult = model.evaluate(testData.xs, testData.labels);
          // const testAccPercent = testResult[1].dataSync()[0] * 100;
          // const testLoss = testResult[0].dataSync()[0];
          // const testAccPercent = testResult[1].dataSync()[0] * 100;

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
          // testResult.forEach(t => t.dispose());

          await tf.nextFrame();
        },
      }
    });
  } finally {
    // Always release the full dataset tensors, whether the run finished all epochs or was stopped early
    data.dispose();
  }

  // Hand the final snapshot back to the caller instead of disposing it. On a natural finish it's
  // the actual trained model the UI should let the user interact with, so we pin it - the caller
  // is expected to releaseModel() it once it stops displaying it. On an explicit stop the caller
  // already reset its own view, so we leave it unpinned: startTraining's next-run cleanup will
  // dispose this exact orphan itself, which is the "cleanup happens on the next run" behavior we want.
  if (!trainingStopped) {
    pinnedModel = currentModel;
  }
  return currentModel;
}

/*
Loads the data, trains the model and plots the loss and accuracy values in the page as training progresses

input:
- onBatchUpdate: callback function to update logs/plots for training loss and accuracy every certain amount of batches
- onEpochUpdate: callback function to update logs/plots for validation loss and accuracy every epoch 
- rgb: a boolean that indicates if the input images are going to be RGB or grayscale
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
  padding,
  kernelSize,
  conv1Filters,
  conv2Filters,
  conv3Filters,
  dataset,
) {
  // Setting the validation set split to 10% of the training data before loading
  const validationSplit = 0.1;

  // Initializing model training tracking variables
  trainingStopped = false;
  isPaused = false;
  resumeTraining = null;

  // Disposing any model snapshot left over from a previous run. If it's still pinned, the UI
  // hasn't released it yet (releaseModel will dispose it itself when that happens), so we leave it be
  if (currentModel && currentModel !== pinnedModel) {
    currentModel.dispose();
  }
  currentModel = null;

  // Getting tensorflow WebGL backend
  await tf.ready();
  tf.getBackend("webgl")
  
  // Getting data
  let data;
  if (dataset == "mnist"){
    data = new MnistData();
  } else if (dataset == "fashion-mnist"){
    data = new FashionMnistData();
  } else if (dataset == "cifar-10"){
    data = new CifarData();
  } else {
    data = new NotMNISTData();
  }
  await data.load(validationSplit);

  // Creating model
  const stride = 1;
  const model = createConvModel(
    rgb,
    stride,
    padding,
    kernelSize,
    conv1Filters,
    conv2Filters,
    conv3Filters,
    dataset
  );
  
  // Starting training
  return await train(
    data,
    model,
    onBatchUpdate,
    onEpochUpdate
  );
}