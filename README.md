<h2>TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Glioma-Meningioma(2026/07/12)</h2>
<h3>Brain Tumor Glioma Meningioma MRI: AI Generated Pseudo Masks Segmentation Challenge</h3>
Sarah T.  Arai<br>
Software Laboratory antillia.com<br><br>
This is the first experiment of Image Segmentation for <b>Brain-Tumor-Glioma-Meningioma MRI</b> subset of 
<a href="https://www.kaggle.com/datasets/fernando2rad/brain-tumor-mri-images-30-classes">
 <b>Brain Tumor 11300 Mri Images 30 Classes</b> 
</a> based on our <a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
TensorFlow-FlexUNet-Image-Segmentation-Model</a> 
(TensorFlow Flexible UNet Image Segmentation Model for Multiclass) , 
and a 512x512 pixels PNG
<a href="https://drive.google.com/file/d/154n47Rz59VRd31o_AeXk5I0YOx0vIPPK/view?usp=sharing">
<b>Brain-Tumor-Glioma-Meningioma-ImageMask-Dataset.zip</b></a> with AI generated psedo colorized masks 
(Glioma:blue, Meningioma:green) </a>
(<a href="https://www.apache.org/licenses/LICENSE-2.0">Apache 2.0</a>), which was derived by us from <br><br>
<a href="https://www.kaggle.com/datasets/fernando2rad/brain-tumor-mri-images-30-classes">
 <b>Brain Tumor 11300 Mri Images 30 Classes</b></a> by Fernando Feltrin.
<br><br>
<hr>
<b>Actual Image Segmentation for Brain-Tumor-Glioma-Meningioma of 512x512 pixels </b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the 
ground truth masks.
<br><br>
<b>class_color_map = {Meningioma:blue, Glioma:green}
</b>
<br><br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/images/1725.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/masks/1725.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test_output/1725.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/images/1040.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/masks/1040.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test_output/1040.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/images/distorted_0.03_rsigma0.5_sigma40_1429.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/masks/distorted_0.03_rsigma0.5_sigma40_1429.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test_output/distorted_0.03_rsigma0.5_sigma40_1429.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1  Dataset Citation</h3>
The dataset used here was derived from <br><br>
<a href="https://www.kaggle.com/datasets/fernando2rad/brain-tumor-mri-images-30-classes">
 <b>Brain Tumor 11300 Mri Images 30 Classes</b></a>
  by Fernando Feltrin.
<br><br>
The following explanation was taken from above web site.
<br><br>
<b>About Dataset</b><br>
<b>A collection of 11300 MRI T1 T2 T1C scans used for the diagnosis of brain tumors</b><br>
<br>
This time I'm bringing you a dataset of brain tumor masses from magnetic resonance imaging.<br>
There are 11300 images at 512x512 pixels, organized into 3 weightings and 30 classes<br>
(Astrocytoma T1, <br>
 Astrocytoma T1C+, <br>
 Astrocytoma T2, <br>
 Ependymoma T1, <br>
 Ependymoma T1C+,<br>
 Ependymoma T2, <br>
 Glioma T1, <br>
 Glioma T1C+, <br>
 Glioma T2,<br>
 Hemangiopericytoma T1,<br>
 Hemangiopericytoma T1C+,<br>
 Hemangiopericytoma T2,<br>
 Meningioma T1,<br>
 Meningioma T1C+,<br>
 Meningioma T2,<br>
 Neurocytoma T1,<br>
 Neurocytoma T1C+,<br>
 Neurocytoma T2, <br>
 Normal T1,<br>
 Normal T1C+,<br>
 Normal T2, <br>
 Oligodendroglioma T1, <br>
 Oligodendroglioma T1C+,<br>
 Oligodendroglioma T2,<br>
 Other T1, <br>
 Other T1C+,<br>
 Other T2, <br>
 Schwannoma T1, <br>
 Schwannoma T1C+, <br>
 Schwannoma T2).<br>
<br>
Together, a JSON file containing the metadata for each of the images (file name, height, width, 
point (a marker positioned exactly in the middle of the lesion*), location, description, and class).
<br><br>
*Except for Normal T1, Normal T1C+, and Normal T2 classes, in these the marker is located in the middle of the image because it does not indicate any lesion.
<br>
*The X and Y references are invisible in the image; they only appear in the metadata for training attention mechanisms in convolutional artificial neural networks.
<br><br>
-Images without patient identifiers, interpreted by radiologists and provided for study purposes.<br>
-Raw images, without any demarcation, correction, or enhancement.<br>
-No synthetic augmentation were applied.
<br><br>
<b>License</b><br>
<a href="https://www.apache.org/licenses/LICENSE-2.0">Apache 2.0</a><br><br>
<h3>
2 Brain-Tumor-Glioma-Meningioma ImageMask Dataset
</h3>
<h3>
2.1 Download ImageMask Dataset
</h3>
 If you would like to train this Brain-Tumor-Glioma-Meningioma Segmentation model by yourself,
please down load our dataset <a href="https://drive.google.com/file/d/154n47Rz59VRd31o_AeXk5I0YOx0vIPPK/view?usp=sharing">
<b>Brain-Tumor-Glioma-Meningioma-ImageMask-Dataset.zip</b>
(<a href="https://www.apache.org/licenses/LICENSE-2.0">Apache 2.0</a>)
</a> on the google drive,
expand the downloaded, and put it under <b>./dataset/</b> to be.
<pre>
./dataset
└─Brain-Tumor-Glioma-Meningioma
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
        ├─images
        └─masks
</pre>
<br>
<b>Brain-Tumor-Glioma-Meningioma Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/Brain-Tumor-Glioma-Meningioma_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images of train and valid datasets is large enough to use for a training set of our segmentation model.
<br><br>
<h3>
2.2 Derivation of Brain-Tumor-Glioma-Meningioma Dataset
</h3>
The folder structure of the original <b>Brain-Tumor-11300-Mri-Images-30-Classes</b> is the following,
but it contains no annotation(mask) files, because it is an image classification dataset.<br>
<pre>
./Brain-Tumor-11300-Mri-Images-30-Classes
├─Astrocytoma T1
├─Astrocytoma T1C+
├─Astrocytoma T2
├─Ependymoma T1
├─Ependymoma T1C+
├─Ependymoma T2
├─Glioma T1
├─Glioma T1C+
├─Glioma T2
├─Hemangiopericytoma T1
├─Hemangiopericytoma T1C+
├─Hemangiopericytoma T2
├─Meningioma T1
├─Meningioma T1C+
├─Meningioma T2
├─Neurocytoma T1
├─Neurocytoma T1C+
├─Neurocytoma T2
├─Normal T1
├─Normal T1C+
├─Normal T2
├─Oligodendroglioma T1
├─Oligodendroglioma T1C+
├─Oligodendroglioma T2
├─Other T1
├─Other T1C+
├─Other T2
├─Schwannoma T1
├─Schwannoma T1C+
└─Schwannoma T2
</pre>
<b>Step 1</b><br>
We generated a 512x512 pixsels master PNG image files from the JPG files in ,
<b>Glioma T2</b>, <b>Meningioma T2</b> and <b>Oligodendroglioma T2</b> sub folders of  
<b>Brain-Tumor-11300-Mri...</b> folder.
<pre>
./Glioma-Meningioma-Oligodendroglioma (<b>987 master PNG files</b>)
 ├─Glioma_10001.png
...
 ├─Glioma_10405.png
 │
 ├─Meningioma_10001.png
...
 ├─Meningioma_10458.png
 │
 ├─Oligodendroglioma_10001.png
...
 └─Oligodendroglioma_10137.png
</pre>
<br>
<b>Step 2</b><br>
We generated the first pseudo masks corresponding to the master images 
by applying an inference (segmentation) method of
a pretrained FlexUNet model <a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BRISC2025-BrainTumor">
TensorFlow-FlexUNet-Image-Segmentation-BRISC2025-BrainTumor
</a> for three classes (Glioma, Meningoma and Pituitary Tumor) to all master images.
<br><br>
<b>Step 3</b><br>
We generated the first augmented ImageMask Dataset from all pairs of master images and the first corresponding pseudo masks, 
by applying our deformation and distortion tools to the pairs.
<ul>
<li><a href="https://github.com/sarah-antillia/Image-Deformation-Tool">Image-Deformation-Tool</a></li>
<li><a href="https://github.com/sarah-antillia/Image-Distortion-Tool">Image-Distortion-Tool</a></li>
</ul>
<br>
<b>Step 4</b><br>
We generated the second pseudo masks corresponding to the master images 
by applying a segmentation method of
a pretrained FlexUNet model
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
TensorFlow-FlexUNet-Image-Segmentation-Model</a>
 trained by the first ImageMask Dataset with two classes masks (Glioma and Meninigoma)
</a> to all master images.
<br><br>
<b>Step 5</b><br>
We finally generated the second augmented 512x512 pixels 
<a href="https://drive.google.com/file/d/154n47Rz59VRd31o_AeXk5I0YOx0vIPPK/view?usp=sharing">
<b>Brain-Tumor-Glioma-Meningioma-Dataset</b>
</a>
 from all pairs of master images and the second pseudo masks, by applying the deformation and distortion tools
  to the pairs.
<br>
<h3>
2.3 Train Sample Images and Masks
</h3>
<b>Train_sample images</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/asset/train_images_sample.png" width="1024" height="auto">
<br>ta
<b>Train_sample_masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/asset/train_masks_sample.png" width="1024" height="auto">
<br>
<h3>
3 Train TensorflowFlexUNet Model
</h3>
 We trained Brain-Tumor-Glioma-Meningioma TensorflowFlexUNet Model by using the following
<a href="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
, which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters=16</b> and a large <b>base_kernels=(11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a <b>large num_layers=8</b> (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
image_width    = 512
image_height   = 512
image_channels = 3
input_normalize = True
normalization  = False
num_classes    = 3
base_filters   = 16
base_kernels  = (11,11)
num_layers    = 8
dropout_rate   = 0.05
dilation       = (1,1)
</pre>

<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>

<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and "dice_coef_multiclass".<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b >Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.4
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b></b><br>
<b>RGB color map</b><br>
rgb color map dict for Brain-Tumor-Glioma-Meningioma 1+2 classes.<br>
<pre>
[mask]
mask_file_format = ".png"
;Brain-Tumor-Glioma-Meningioma 1+2
;                  Meningioma:blue, Glioma:green      
rgb_map = {(0,0,0):0, (0,0,255):1, (0,255,0):2,}       
</pre>
<b>Epoch change inference callbacks</b><br>
Enabled epoch_change_infer callback.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
epoch_changeinfer        = False
epoch_changeinfer_dir    = "./epoch_changeinfer"
num_infer_images         = 6
</pre>
By using this epoch_change_infer callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> <br> 
<b>Epoch_change_inference output at starting (1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middle-point (23,24,25)</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/asset/epoch_change_infer_at_middlepoint.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (48,49,50)</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>

<br>
In this experiment, the training process was terminated at epoch 50.<br><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/asset/train_console_output_at_epoch50.png" width="880" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/eval/train_metrics.png" width="520" height="auto"><br>

<br>
<a href="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4 Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma</b> folder,
and run the following bat file to evaluate TensorflowFlexUNet model for Brain-Tumor-Glioma-Meningioma.<br>
<pre>
>./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetEvaluator.py  ./train_eval_infer.config
</pre>
Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/asset/evaluate_console_output_at_epoch50.png" width="880" height="auto">
<br><br>Image-Segmentation-Brain-Tumor-Glioma-Meningioma

<a href="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) to this Brain-Tumor-Glioma-Meningioma/test was low, and dice_coef_multiclass high as shown below.
<br>
<pre>
categorical_crossentropy,0.0085
dice_coef_multiclass,0.9962
</pre>
<br>
<h3>5 Inference</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma</b> folder
, and run the following bat file to infer segmentation regions for images by the Trained-TensorflowFlexUNet model for Brain-Tumor-Glioma-Meningioma.<br>
<pre>
>./3.infer.bat
</pre>
This simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/asset/mini_test_masks.png" width="1024" height="auto"><br>
<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks for  Brain-Tumor-Glioma-Meningioma of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the 
ground truth masks.
<br><br>
<b>class_color_map = {Meningioma:blue, Glioma:green}</b>
<br>
<br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/images/1929.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/masks/1929.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test_output/1929.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/images/1948.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/masks/1948.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test_output/1948.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/images/distorted_0.02_rsigma0.5_sigma40_1690.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/masks/distorted_0.02_rsigma0.5_sigma40_1690.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test_output/distorted_0.02_rsigma0.5_sigma40_1690.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/images/1096.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/masks/1096.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test_output/1096.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/images/deformed_alpha_1300_sigmoid_9_1775.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/masks/deformed_alpha_1300_sigmoid_9_1775.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test_output/deformed_alpha_1300_sigmoid_9_1775.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/images/distorted_0.02_rsigma0.5_sigma40_1461.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test/masks/distorted_0.02_rsigma0.5_sigma40_1461.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Glioma-Meningioma/mini_test_output/distorted_0.02_rsigma0.5_sigma40_1461.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1. TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Balanced-MRI</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Balanced-MRI">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Balanced-MRI
</a>
<br>
<br>
<b>2. TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Unified-MRI</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Unified-MRI">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Unified-MRI
</a>
<br>
<br>
<b>3. TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Consolidated-MRI</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Consolidated-MRI">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Consolidated-MRI
</a>
<br>
<br>
<b>4. TensorFlow-FlexUNet-Image-Segmentation-Crystal-Clean-Brain-Tumor</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Crystal-Clean-Brain-Tumor">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Crystal-Clean-Brain-Tumor
</a>
<br>
<br>
<b>5. TensorFlow-FlexUNet-Image-Segmentation-Figshare-BrainTumor</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Figshare-BrainTumor">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Figshare-BrainTumor
</a>
<br>
<br>
<b>6. TensorFlow-FlexUNet-Image-Segmentation-BRISC2026-Brain-Tumor</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BRISC2026-Brain-Tumor">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BRISC2026-Brain-Tumor
</a>
<br>
<br>
<b>7. TensorFlow-FlexUNet-Image-Segmentation-BRISC2025-BrainTumor</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BRISC2025-BrainTumor">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BRISC2025-BrainTumor
</a>
<br>
<br>
<b>8. TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-MRI </b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-MRI">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-MRI
</a>
<br>
<br>
<b>9. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model</a>
<br>
<br>
