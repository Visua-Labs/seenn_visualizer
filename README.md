# Welcome to SeeNN Visualizer 😁

<br>
<div align="center">
  <img width="700" alt="seenn_visualizer" src="https://github.com/user-attachments/assets/e685bc60-43d3-4d17-9550-3b2488067eb9" />
  <br><br>
  <sup><i>Overview of the SeeNN Visualizer interface. The website is captured visualizing a CNN trained on MNIST for two epochs. The dashboard simultaneously illustrates the network's final learned kernels, training/validation metrics, and layer-by-layer activations (convolutional and fully connected) for a user-drawn digit "7". Additionally, the bottom-right panel displays a 2D projection of the test set latent space. The user's input is highlighted as a large grey marker nested within the correct class cluster (purple), as confirmed by the interactive tooltip of a neighboring data point.</i></sup>
</div>
<br>

We present **[SeeNN Visualizer](https://seenn-visualizer.netlify.app/)**, an open-source interactive visualization and interpretability pipeline designed to foster intuitive comprehension of CNN training dynamics. Drawing inspiration from established MLP interpretability frameworks, SeeNN Visualizer bridges traditional CNN interpretability techniques with novel temporal tracking. It integrates classic paradigms, enabling users to author custom inputs, witness real-time filter activations, and observe animated dimensionality-reduced representations of the latent space, with visual tracking of evolving kernels throughout training. By synthesizing these approaches, our system provides a comprehensive, dual-perspective experience of both inference and training, offering deeper insights into what a network learns as it learns.

---

## Building Your Own Version

If you want to run it locally to make some changes and build your own version of the app, that's absolutely possible. For starters, make sure you have [`npm`](https://www.npmjs.com/) installed, then run `git clone https://github.com/Visua-Labs/seenn_visualizer.git` to clone the repo, navigate inside the repo folder with `cd seenn_visualizer`, and install all the dependencies with `npm install`. At this point, you'll be able to run it locally with `npm run dev`.

## Attributions

If you found this work interesting and helpful to your own research, please cite it:

```text
[FUTURE CITATION]
```

We also encourage you to check out and cite these two projects that were highly influential to our work: [Tensorflow Playground](https://playground.tensorflow.org/#activation=tanh&batchSize=10&dataset=circle&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&networkShape=4,2&seed=0.12739&showTestData=false&discretize=false&percTrainData=50&x=true&y=true&xTimesY=false&xSquared=false&ySquared=false&cosX=false&sinX=false&cosY=false&sinY=false&collectStats=false&problem=classification&initZero=false&hideText=false) and [3D Visualization of CNNs](https://adamharley.com/nn_vis/cnn/3d.html).
