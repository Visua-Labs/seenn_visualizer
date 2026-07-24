import { useState, useEffect, useMemo, useRef } from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer} from 'recharts';

// @ts-ignore
import { startTraining, resume, setPaused, setStopped, isTrainingStopped, releaseModel, createConvModel, projectTo2D } from "./model/nn.js";

import * as AppElements from "./app_elements.tsx";
import * as tf from '@tensorflow/tfjs';

// For next meeting:
// - [ ] Look into gradient computation to see why first layer is changing so little
// - [ ] Data augmentation for training. We fucking need to generalize better, what the fuck!
// - [ ] Check prediction for custom input! Weird stuff there!
// - [ ] Comment our new function for interpretability :)
// - [ ] Fix the hover tooltip bug (right limit).

export default function App() {
  // Defining CNN training control and tracking state variables
  const [trainingStarted, setTrainingStarted] = useState(false);
  const [trainingActive, setTrainingActive] = useState(false);
  const [trainingStopped, setTrainingStopped] = useState(true);
  const [trainLossData, setTrainLossData] = useState<{batch: number, loss: number}[]>([]);
  const [valLossData, setValLossData] = useState<{batch: number, valLoss: number}[]>([]);
  const [trainAccData, setTrainAccData] = useState<{batch: number, acc: number}[]>([]);
  const [valAccData, setValAccData] = useState<{batch: number, valAcc: number}[]>([]);

  // Defining dataset selection state variable
  const [dataset, setDataset] = useState<AppElements.DatasetKey>("mnist");
  const [cifarClass, setCifarClass] = useState<AppElements.CifarKey>("airplane");
  const [datasetChanged, setDatasetChanged] = useState(false);
  
  // Defining the hyperparameter sliders
  const [sliders, setSliders] = useState<AppElements.SliderSpec[]>(
    [
      { key: "padding", label: "Padding", min: 0, max: 1, step: 1, value: 0 },
      { key: "kernel", label: "Kernel Size", min: 3, max: 7, step: 1, value: 5 },
      { key: "filters1", label: "Filters in Conv. 1", min: 4, max: 12, step: 4, value: 4 },
      { key: "filters2", label: "Filters in Conv. 2", min: 8, max: 24, step: 8, value: 8 },
      { key: "filters3", label: "Filters in Conv. 3", min: 8, max: 24, step: 8, value: 16 },
    ],
  );
  
  // Getting slider values for model
  const getSlider = (key: string, fallback: number) =>
      sliders.find(s => s.key === key)?.value ?? fallback;

  const stride = 1;
  const padding = getSlider("padding", 0);
  const kernelSize = getSlider("kernel", 5);
  const conv1Filters = getSlider("filters1", 4);
  const conv2Filters = getSlider("filters2", 8);
  const conv3Filters = getSlider("filters3", 8);
  const rgb = dataset === "cifar-10";
  
  // Defining the initial model for forward pass. Uses the lazy useState initializer form so
  // createConvModel only runs on mount, not on every re-render (a plain value argument would
  // otherwise allocate and immediately orphan a full model's worth of tensors on every render)
  const [model, setModel] = useState<tf.LayersModel | null>(() => createConvModel(
        rgb,
        stride,
        padding,
        kernelSize,
        conv1Filters,
        conv2Filters,
        conv3Filters,
        dataset
      ));

  const [latentPoints, setPoints] = useState<AppElements.LatentPoint[]>([]);
  const [userLatentPoint, setUserPoint] = useState<AppElements.LatentPoint | null>(null);

  const [maxActivations, setMaxActivations] = useState<tf.Tensor[]>([]);
  const [activationsUser, setActivationsUser] = useState<tf.Tensor[]>([]);

  // Refs mirror the tensor/model-holding state above, purely so disposal can read "what's current"
  // without going through a setState updater callback. React (in StrictMode) may invoke updater
  // callbacks twice to help surface impurities - fine for pure state transitions, but disposing a
  // tensor is a side effect, so doing it inside an updater double-frees. Refs sidestep that: they're
  // plain mutable values React never replays.
  const modelRef = useRef(model);
  const pointsRef = useRef<AppElements.LatentPoint[]>([]);
  const userPointRef = useRef<AppElements.LatentPoint | null>(null);
  const maxActivationsRef = useRef<tf.Tensor[]>([]);
  const activationsUserRef = useRef<tf.Tensor[]>([]);

  // Swaps in a new preview model, releasing the outgoing one. Goes through releaseModel (rather
  // than calling .dispose() directly) because the outgoing model may be one nn.js handed out
  // (a paused snapshot or the final trained model) - releaseModel keeps nn.js's own bookkeeping
  // in sync so it never later touches an already-disposed model. Safe for plain createConvModel
  // models too, which nn.js never tracks.
  function replaceModel(next: tf.LayersModel | null) {
    const prev = modelRef.current;
    if (prev && prev !== next) releaseModel(prev);
    modelRef.current = next;
    setModel(next);
  }

  function replaceActivationsUser(next: tf.Tensor[]) {
    activationsUserRef.current.forEach(t => t.dispose());
    activationsUserRef.current = next;
    setActivationsUser(next);
  }

  function replaceUserPoint(next: AppElements.LatentPoint | null) {
    userPointRef.current?.imageSrc?.dispose();
    userPointRef.current = next;
    setUserPoint(next);
  }

  function replaceMaxActivations(next: tf.Tensor[]) {
    maxActivationsRef.current.forEach(t => t.dispose());
    maxActivationsRef.current = next;
    setMaxActivations(next);
  }

  function replacePoints(next: AppElements.LatentPoint[]) {
    pointsRef.current.forEach(p => p.imageSrc?.dispose());
    pointsRef.current = next;
    setPoints(next);
  }

  // Function that updates the model whenever the value of any of the sliders change
  useEffect(() => {
    replaceModel(createConvModel(
      rgb,
      stride,
      padding,
      kernelSize,
      conv1Filters,
      conv2Filters,
      conv3Filters,
      dataset
    ));
  }, [rgb, padding, kernelSize, conv1Filters, conv2Filters]);

  // The activations wrapper only needs to be rebuilt when the model itself changes, not on every
  // canvas stroke - it wraps model's existing layers (no new weight tensors), so it's not disposed here
  const activationModel = useMemo(() => {
    if (!model) return null;
    const outputs: tf.SymbolicTensor[] = [
      model.getLayer("conv1").output as tf.SymbolicTensor,
      model.getLayer("conv2").output as tf.SymbolicTensor,
      model.getLayer("conv3").output as tf.SymbolicTensor,
      model.getLayer("dense1").output as tf.SymbolicTensor,
      model.getLayer("dense2").output as tf.SymbolicTensor,
    ];
    return tf.model({
      inputs: model.inputs,
      outputs: outputs
    });
  }, [model]);

  // ActivationGrid/FCGrid key their redraw effect off the identity of the `activations` array they
  // receive. Slicing inline in JSX (maxActivations.slice(...)) allocates a brand new array on every
  // single App render, whether or not maxActivations/activationsUser actually changed - which made
  // those components re-run their whole tensor-processing pipeline (unstack + recolor + toPixels)
  // on every unrelated re-render instead of only when there's genuinely new data to show. Memoizing
  // the slices keeps their identity stable across renders that don't touch the underlying arrays.
  const maxActivationsConv1 = useMemo(() => maxActivations.slice(0, 1), [maxActivations]);
  const maxActivationsConv2 = useMemo(() => maxActivations.slice(1, 2), [maxActivations]);
  const maxActivationsConv3 = useMemo(() => maxActivations.slice(2, 3), [maxActivations]);
  const activationsUserConv1 = useMemo(() => activationsUser.slice(0, 1), [activationsUser]);
  const activationsUserConv2 = useMemo(() => activationsUser.slice(1, 2), [activationsUser]);
  const activationsUserConv3 = useMemo(() => activationsUser.slice(2, 3), [activationsUser]);
  const activationsUserFc1 = useMemo(() => activationsUser.slice(3, 4), [activationsUser]);
  const activationsUserFc2 = useMemo(() => activationsUser.slice(4, 5), [activationsUser]);

  // Handling forward passes on canvas updates
  const handleCanvasUpdate = async (canvas: HTMLCanvasElement) => {

    const imgSize = dataset === "cifar-10" ? 32 : 28;
    const numChannels = dataset === "cifar-10" ? 3 : 1;

    // Converts canvas to tensor in a clean-GPU fashion to make sure the app doesn't crash
    const tensor = tf.tidy(() => {
      return tf.browser.fromPixels(canvas, numChannels)
        .resizeNearestNeighbor([imgSize, imgSize])
        .toFloat()
        .div(tf.scalar(255.0))
        .expandDims(0);
    });

    const newActivationsUser = activationModel!.predict(tensor) as tf.Tensor[];
    replaceActivationsUser(newActivationsUser);

    // Computing prediction and syncing GPU and browser data
    const prediction = model?.predict(tensor) as tf.Tensor;
    const predictedClass = prediction.argMax(1);
    const predictedValue = predictedClass.dataSync()[0];
    predictedClass.dispose();

    // Computing projection of user input on the latent space
    if (latentPoints.length > 0) {
      const embedding2D = await projectTo2D(tensor);
      const newImageSrc = tensor.gather(0);
      replaceUserPoint({
        id: latentPoints.length,
        x: embedding2D[0][0],
        y: embedding2D[0][1],
        label: predictedValue,
        imageSrc: newImageSrc,
        imageSrcUrl: "",
        color: 0x999999,
        radius: 14
      });
    }

    // Manual final garbage collection of tensors
    prediction.dispose();
    tensor.dispose();
  };
  
  // Assyncronous function to handle training when training button is clicked
  async function handleTrain() {
    setTrainingStopped(false);
    setTrainingStarted(true);
    setTrainingActive(true);

    setTrainLossData([]);
    setValLossData([]);
    setTrainAccData([]);
    setValAccData([]);
    
    // Set the model inside App.tsx to null to free space
    replaceModel(null);
    // Start training process and wait (within the function) until it finishes
    const trainedModel = await startTraining(
      (batch: number, loss: number, acc: number, maxActivations: tf.Tensor[]) => {
        setTrainLossData(prev => [...prev, { batch, loss }]);
        setTrainAccData(prev => [...prev, { batch, acc }]);
        replaceMaxActivations(maxActivations);
      },
      (batch: number, valLoss: number, valAcc: number, points: AppElements.LatentPoint[]) => {
        setValLossData(prev => [...prev, { batch, valLoss }]);
        setValAccData(prev => [...prev, { batch, valAcc }]);
        replacePoints(points);
      },
      rgb,
      padding,
      kernelSize,
      conv1Filters,
      conv2Filters,
      conv3Filters,
      dataset,
    );
    setTrainingStarted(false);
    setTrainingActive(false);

    // If training finished on its own (no explicit Stop/Restart), show the actual trained model
    // so canvas predictions reflect it. On an explicit stop, stopTraining() already reset the
    // preview model - leave it alone here; the returned snapshot is an unpinned orphan that
    // nn.js will clean up itself the next time training starts.
    if (!isTrainingStopped()) {
      replaceModel(trainedModel);
    }
  };

  /*
  Dictates what happens when training is paused. Sets the training active state to false, paused state to true and signals the training process to pause through the nn module
  */
  async function pauseTraining(){
    setTrainingActive(false);
    replaceModel(setPaused(true));
  }

  /*
  Dictates what happens when training is resumed. Sets the training active state to true, paused state to false and signals the training process to resume through the nn module
  */
  async function resumeTraining(){
    setTrainingActive(true);
    setPaused(false);
    resume();
  }

  /*
  The function that handles toggling between play and pause states on play/pause button click
  */
  const handlePlayPause = () => {
    if (!trainingStarted) {
      handleTrain();      // first press: start
    } else if (trainingActive) {
      pauseTraining();    // currently running: pause
    } else {
      resumeTraining();   // paused: resume
    }
  };

  /*
  Dictates what happens when training is stopped. Sets the training stopped state to true, training active state to false and signals the training process to stop through the nn module. It also resets all the training and validation data to empty arrays to clear the graphs
  */
  async function stopTraining(){
    setTrainingStopped(true);
    setTrainingStarted(false);
    setStopped(true);
    resume();
    setTrainLossData([]);
    setValLossData([]);
    setTrainAccData([]);
    setValAccData([]);
    replaceModel(createConvModel(
      rgb,
      stride,
      padding,
      kernelSize,
      conv1Filters,
      conv2Filters,
      conv3Filters,
      dataset
    ));
    replacePoints([]);
    replaceMaxActivations([]);
    replaceUserPoint(null);
  }

  // // Defining dataset selection state variable
  // const [dataset, setDataset] = useState<AppElements.DatasetKey>("mnist");

  // Effectily building the app interfaces and interactions
  return (
    <div
      style={{
        minHeight: "100vh",
        background: "#111317",
        color: "white",
        fontFamily: 'ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji"',
      }}
    >
      <div
        style={{
          margin: "0 auto",
          padding: "28px 18px 24px",
          display: "flex",
          flexDirection: "column",
          gap: 18,
        }}
      >
        {/* Title and subtitle */}
        <div
          style={{
            textAlign: "center",
            marginTop: 6
          }}
        >
          <div
            style={{
              fontSize: 50,
              fontWeight: 800,
              letterSpacing: 1.0
            }}
          >
            SeeNN  Visualizer
          </div>
          <div
            style={{
              fontSize: 18,
              fontWeight: 300,
              letterSpacing: 0.2,
              textAlign: "justify",
            }}
          > 
            <p>Welcome to <b>SeeNN Visualizer</b> by <a href="#">Visua Labs</a>! Inspired by the <a href="https://playground.tensorflow.org/#activation=tanh&batchSize=10&dataset=circle&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&networkShape=4,2&seed=0.57289&showTestData=false&discretize=false&percTrainData=50&x=true&y=true&xTimesY=false&xSquared=false&ySquared=false&cosX=false&sinX=false&cosY=false&sinY=false&collectStats=false&problem=classification&initZero=false&hideText=false">TensorFlow Playground</a> and Adam Harley's <a href="https://adamharley.com/nn_vis/cnn/3d.html">3D CNN</a>, this tool lets you see what convolutional neural networks are learning. We've added a way to watch every single filter evolve in real-time as the network trains. Tweak your parameters, pick a dataset, and hit ► to start! Keep in mind that these settings lock once training begins until you hit ⟳. As for custom inputs, you can hit <b>||</b> mid-training and draw your own (or pick an image in the case of CIFAR-10) to see its activations and latent space mapping. The playground is yours: experiment, compare setups, and have as much fun as we had developing it &#128513;</p>
          </div>        
        </div>

        {/* Control row */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 12,
            flexWrap: "wrap"
          }}
        >
          {/* Training button and epoch count */}
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center"
            }}
          >
            <div 
              style ={{
                display: "flex",
                flexDirection: "row", 
                gap: 10
              }}
            >
              <button
                onClick={handlePlayPause}
                style={{
                  width: 50,
                  height: 50,
                  padding: "10px 24px",
                  background: "#cd5ffc",
                  color: "white",
                  border: "none",
                  borderRadius: 15,
                  fontSize: 30,
                  position: "relative",
                }}
              >
                <span style={{
                  position: "absolute",
                  inset: 26,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: 18,
                  lineHeight: 1,
                }}>
                {trainingActive ? "\u00A0▌▌" : "▶︎"}
                </span>
              </button>

              {/* Restart button */}
              <button
                onClick={stopTraining}
                style={{
                  width: 50,
                  height: 50,
                  padding: "10px 24px",
                  background: "#cd5ffc",
                  color: "white",
                  border: "none",
                  borderRadius: 50,
                  fontSize: 30,
                  position: "relative",
                }}
              >
                <span style={{
                  position: "absolute",
                  inset: 5,
                  paddingLeft: "5px",
                  display: "flex",
                  alignItems: "start",
                  justifyContent: "center",
                  fontSize: 40,
                  lineHeight: 1,
                }}>
                ⟳
                </span>
              </button>
            </div>
            {/* <span
              style={{
                marginTop: 5,
                fontSize: 16,
                color: "#ffffff"
              }}
            >
              Epoch {valLossData.length+1}
            </span> */}
          </div>

          {/* Hyperparameter sliders*/}
          <AppElements.SliderRow
            training={trainingStopped}
            items={sliders}
            onChange={(key, newValue) => {
              setSliders(prev =>
                prev.map(s =>
                  s.key === key ? { ...s, value: newValue } : s
                )
              );
            }}
          />
        </div>

        {/* Main layout split in 15 / 45 / 40 */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "15fr 45fr 40fr",
            gap: 16,
            alignItems: "start",
          }}
        >
          {/* Left column with dataset selection and custom input canvas */}
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <AppElements.SquarePanel title="Dataset" subtitle={<AppElements.InfoButton text="Choose a dataset to train your CNN." />} training={trainingStopped} latentLock={false} epoch={0} height={313}>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr",
                  gap: 12,
                  width: "100%",
                  height: "100%",
                }}
              >
                <AppElements.DatasetTile
                  training={trainingStopped}
                  label="MNIST"
                  imageSrc="/mnist.png"
                  selected={dataset === "mnist"}
                  onClick={() => setDataset("mnist")}
                />

                <AppElements.DatasetTile
                  training={trainingStopped}
                  label="notMNIST"
                  imageSrc="/notMNIST.png"
                  selected={dataset === "notMNIST"}
                  onClick={() => setDataset("notMNIST")}
                />

                <AppElements.DatasetTile
                  training={trainingStopped}
                  label="Fashion-MNIST"
                  imageSrc="/fashion_mnist.png"
                  selected={dataset === "fashion-mnist"}
                  onClick={() => setDataset("fashion-mnist")}
                />

                <AppElements.DatasetTile
                  training={trainingStopped}
                  label="CIFAR-10"
                  imageSrc="/cifar10.png"
                  selected={dataset === "cifar-10"}
                  onClick={() => {setDataset("cifar-10"); setDatasetChanged(true)}}
                />
              </div>
            </AppElements.SquarePanel>
            
            {/* If the dataset is CIFAR-10 use buttons, otherwise use the canvas */}
            <AppElements.SquarePanel title="Custom Input" subtitle={<AppElements.InfoButton text="Draw your own input, see how it activates the filters, get a class prediction for it, and finally see where it lands on the embedding space."/>} training={!trainingActive} latentLock={false} epoch={0} height={300}>
              {dataset === "cifar-10" ? 
                (<AppElements.CifarPanel onExport={handleCanvasUpdate} setUserPoint={replaceUserPoint} setActivationsUser={replaceActivationsUser} cifarClass={cifarClass} setCifarClass={setCifarClass} trainingActive={trainingActive} datasetChanged={datasetChanged} setDatasetChanged={setDatasetChanged} />) :
                (!trainingActive? <AppElements.DrawCanvas onExport={handleCanvasUpdate} setUserPoint={replaceUserPoint} setActivationsUser={replaceActivationsUser} size={240} brushSize={9} /> : <AppElements.EmptyCanvas setUserPoint={replaceUserPoint} setActivationsUser={replaceActivationsUser} size={240} />)}
              </AppElements.SquarePanel>
          </div>

          {/* Activation panels stacked on top of each other */}
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 17
            }}
          >
            {/* Activation maps panel */}
            <div
              style={{
                width: "97%",
                background: "rgba(255,255,255,0.035)",
                border: "1px solid rgba(255,255,255,0.06)",
                borderRadius: 16,
                padding: 12,
                display: "flex",
                flexDirection: "column",
                gap: 15
              }}
            >
              <div 
                style={{
                  display: "flex",
                  flexDirection: "row",
                  gap: 10,
                  alignItems: "center"
                }}
              >
                <div 
                  style={{ 
                    color: "rgba(255,255,255,0.9)", 
                    fontSize: 18, 
                    fontWeight: 600 
                  }}
                >
                  Activation Maps of Convolutional Layers
                </div>
                <AppElements.InfoButton text="This panel shows an aggregation of the kernels for each filter. It provides an intuitive visualization of the features that each filter is looking for in an image. Keep in mind that the network's receptive field grows with its depth, meaning different layers operate on different scales. Because of this, you might find similar feature detectors across multiple layers, just looking for patterns at different sizes. This panel is only active during training."/>
              </div>
               
              <div
                style={{
                  display: "flex",
                  flexDirection: "row",
                  gap: 12,
                  flexWrap: "wrap",
                  paddingBottom: 4,
                  alignItems: "center",
                  justifyContent: "space-around"
                }}
              >
                <AppElements.ActivationGrid title="Conv Layer 1" activations={maxActivationsConv1} count={sliders.find(slider => slider.key === "filters1")?.value} columns={4} />
                <AppElements.ActivationGrid title="Conv Layer 2" activations={maxActivationsConv2} count={sliders.find(slider => slider.key === "filters2")?.value} columns={4} />
                <AppElements.ActivationGrid title="Conv Layer 3" activations={maxActivationsConv3} count={sliders.find(slider => slider.key === "filters3")?.value} columns={8} width={95} />
              </div>
            </div>

            {/* Activations panel from the user input */}
            <div
              style={{
                width: "97%",
                background: "rgba(255,255,255,0.035)",
                border: "1px solid rgba(255,255,255,0.06)",
                borderRadius: 16,
                padding: 12,
                display: "flex",
                flexDirection: "column",
                gap: 15
              }}
            >
              <div 
                style={{
                  display: "flex",
                  flexDirection: "row",
                  gap: 10,
                  alignItems: "center"
                }}
              >
                <div 
                  style={{ 
                    color: "rgba(255,255,255,0.9)", 
                    fontSize: 18, 
                    fontWeight: 600 
                  }}
                >
                  Activations on Custom Input
                </div>
                <AppElements.InfoButton text="This panel shows the activations of the convolutional and fully connected layers when the user provided input is passed through the network. It is only active when there is a user input and will update in real time as the user draws on the canvas (or select another image for CIFAR-10)."/>
              </div>
     
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "80fr 20fr",
                  gap: 16,
                  alignItems: "center",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    flexDirection: "row",
                    flexWrap: "wrap",
                    gap: 10,
                    justifyContent: "space-around",
                    alignItems: "center"
                  }}
                >
                  <AppElements.ActivationGrid title="Conv Layer 1" activations={activationsUserConv1} count={sliders.find(slider => slider.key === "filters1")?.value} columns={4} width={40}/>
                  <AppElements.ActivationGrid title="Conv Layer 2" activations={activationsUserConv2} count={sliders.find(slider => slider.key === "filters2")?.value} columns={4} width={40}/>
                  <AppElements.ActivationGrid title="Conv Layer 3" activations={activationsUserConv3} count={sliders.find(slider => slider.key === "filters3")?.value} columns={8} width={95}/>
                </div>

                <div
                  style={{
                    display: "flex",
                    flexDirection: "row",
                    gap: 8,
                    alignItems: "center",
                  }}
                >
                  <AppElements.FCGrid title="FC Layer 1" fcActivations={activationsUserFc1} count={64} />
                  <AppElements.FCGrid title="FC Layer 2" fcActivations={activationsUserFc2} count={10} rowsPerColumn={10} />
                </div>
              </div>
            </div>
          </div>

          {/* Training curves and test set projections */}
          <div
            style={{ 
              display: "flex", 
              flexDirection: "column", 
              gap: 16 
            }}
          >
            <div 
              style={{
                display: "flex",
                flexDirection: "row",
                width: "100%",
                justifyContent: "space-between"
              }}
            >

              {/* Loss graphs */}
              <div 
                style={{
                  background: "rgba(255,255,255,0.035)",
                  border: "1px solid rgba(255,255,255,0.08)",
                  borderRadius: 16,
                  padding: 12,
                  display: "flex",
                  flexDirection: "column",
                  gap: 10,
                  width: "40%"
                }}
              >
                <div 
                  style={{
                    color: "rgba(255,255,255,0.9)", 
                    fontSize: 14, 
                    fontWeight: 600 
                  }}
                >
                  Loss Curves
                </div>
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart>
                    <XAxis
                      dataKey="batch"
                      type="number"
                      domain={
                        [0, trainLossData[trainLossData.length - 1]?.batch ?? 'auto']
                      }
                      label={{
                        value: "Batch",
                        fill: "rgba(255,255,255,0.5)",
                        fontSize: 14,
                        position: "insideBottom",
                        offset: -2
                      }}
                      tick={{
                        fill: "rgba(255,255,255,0.5)",
                        fontSize: 11
                      }}

                    />
                    <YAxis
                      label={{ 
                        value: "Loss",
                        angle: -90,
                        fill: "rgba(255,255,255,0.5)",
                        fontSize: 14,
                        dx: -2
                      }}
                      tick={{
                        fill: "rgba(255,255,255,0.5)", 
                        fontSize: 11
                      }}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "#1e2025",
                        border: "1px solid rgba(255,255,255,0.1)",
                        borderRadius: 8
                      }}
                      labelStyle={{
                        color: "rgba(255,255,255,0.6)",
                        fontSize: 12
                      }}
                      labelFormatter={
                        (val) => `Batch ${val}`
                      }
                      formatter={
                        (val, name) => [typeof val === "number" ? val.toFixed(3) : "", name === "Training" ? "Loss" : "Val Loss"]
                      }
                    />
                    {trainLossData.length > 1 && (
                      <Line type="monotone" dataKey="loss" data={trainLossData} stroke="#cd5ffc" dot={false} strokeWidth={1.5} name="Training"/>
                    )}
                    <Line type="monotone" dataKey="valLoss" data={valLossData} stroke="#eabaff" strokeWidth={2.0} dot={{r: 4, fill: "#eabaff"}} name="Validation" />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* Accuracy graphs */}
              <div 
                style={{
                  background: "rgba(255,255,255,0.035)",
                  border: "1px solid rgba(255,255,255,0.08)",
                  borderRadius: 16,
                  padding: 12,
                  display: "flex",
                  flexDirection: "column",
                  gap: 10,
                  width: "40%"
                }}
              >
                <div 
                  style={{ 
                    color: "rgba(255,255,255,0.9)", 
                    fontSize: 14, 
                    fontWeight: 600 
                  }}
                >
                  Accuracy Curves
                </div>
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart>
                    <XAxis
                      dataKey="batch"
                      type="number"
                      domain={
                        [0, trainAccData[trainAccData.length - 1]?.batch ?? 'auto']
                      }
                      label={{ 
                        value: "Batch", 
                        fill: "rgba(255,255,255,0.5)", 
                        fontSize: 14,
                        position: "insideBottom",
                        offset: -2
                      }}
                      tick={{
                        fill: "rgba(255,255,255,0.5)",
                        fontSize: 11
                      }}
                    />
                    <YAxis
                      label={{
                        value: "Accuracy",
                        angle: -90,
                        fill: "rgba(255,255,255,0.5)",
                        fontSize: 14,
                        dx: -2
                      }}
                      tick={{
                        fill: "rgba(255,255,255,0.5)",
                        fontSize: 11
                      }}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "#1e2025",
                        border: "1px solid rgba(255,255,255,0.1)", borderRadius: 8
                      }}
                      labelStyle={{ 
                        color: "rgba(255,255,255,0.6)",
                        fontSize: 12 
                      }}
                      labelFormatter={
                        (val) => `Batch ${val}`
                      }
                      formatter={
                        (val, name) => [typeof val === "number" ? val.toFixed(3) : "", name === "Training" ? "Accuracy" : "Val Accuracy"]
                      }
                    />
                    {trainAccData.length > 1 && (
                      <Line type="monotone" dataKey="acc" data={trainAccData} stroke="#cd5ffc" dot={false} strokeWidth={1.5} name="Training"/>
                    )}
                    <Line type="monotone" dataKey="valAcc" data={valAccData} stroke="#eabaff" strokeWidth={2.0} dot={{r: 4, fill: "#eabaff"}} name="Validation" />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* Shared legend*/}
              <div
                style={{
                  width: "8%",
                  alignSelf: "center",
                  background: "rgba(255,255,255,0.035)",
                  border: "1px solid rgba(255,255,255,0.08)",
                  borderRadius: 16,
                  padding: "10px 12px",
                  display: "flex",
                  flexDirection: "column",
                  justifyContent: "center",
                  gap: 10,
                }}
              >
                <div
                  style={{
                    display: "flex", 
                    alignItems: "center", 
                    gap: 8
                  }}
                >
                  <span
                    style={{ 
                      width: 16, 
                      height: 8, 
                      background: "#cd5ffc", 
                      display: "inline-block", 
                      borderRadius: 2 
                    }} 
                  />
                  <span 
                    style={{ 
                      color: "rgba(255,255,255,0.85)", 
                      fontSize: 13 
                    }}
                  >Train</span>
                </div>

                <div
                  style={{ 
                    display: "flex", 
                    alignItems: "center", 
                    gap: 8 
                  }}
                >
                  <span 
                    style={{
                      width: 16,
                      height: 8,
                      background: "#eabaff", 
                      display: "inline-block", 
                      borderRadius: 2 
                    }} 
                  />
                  <span 
                    style={{
                      color: "rgba(255,255,255,0.85)",
                      fontSize: 13
                    }}
                  >Val.</span>
                </div>
              </div>
            </div>

            <AppElements.SquarePanel title="Latent Space Projection" subtitle={<AppElements.InfoButton text="Projection of the test set onto a 2 dimensional plane for visualizing the latent space. Point colors indicate their class. When hovered, points will show a tooltip containing the image and label associated with them. The user drawn input will be shown with a slightly bigger point in light grey with white border for emphasis."/>} training={trainingStopped} latentLock={true} epoch={valLossData.length} height={410}>
              <AppElements.LatentSpace
                points={latentPoints}
                userPoint={userLatentPoint}
                width={680}
                height={380}
                durationMs={800}
                dataset={dataset}
              />
            </AppElements.SquarePanel>
          </div>
        </div>
      </div>
    </div>
  );
}