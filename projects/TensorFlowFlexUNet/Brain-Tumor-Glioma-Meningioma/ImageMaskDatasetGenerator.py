# Copyright 2026 antillia.com Toshiyuki Arai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ImageMaskDatasetGenerator.py
# 2026/01/29 

import os
import glob
import cv2
import shutil

import numpy as np
#import itk
import SimpleITK as sitk
import traceback


class ImageMaskDatasetGenerator:
  def __init__(self, size=512):
    pass
    self.file_format = ".png"
    self.RESIZE      = (512, 512)
  
  def normalize(self, image):
    min = np.min(image)/255.0
    max = np.max(image)/255.0
    scale = (max - min)
    if scale == 0:
      scale +=  1
    image = (image -min) / scale
    image = image.astype('uint8') 
    return image

 
  def colorize_mask(self, mask):
    h, w = mask.shape[:2]
    colorized = np.zeros((h, w, 3), dtype=np.uint8) 
    #yelloow mazenta
    rgb_colors =[(255,0,0), (0,255,0), (0,255,255), (128,128,128),(255,255,255)]
    for i, color in enumerate(rgb_colors):
      (r, g, b) = color
      colorized[np.equal(mask,i+1)] = (b, g, r)
    return colorized
  

  def generate(self, images_dir, masks_dir, output_images_dir, output_masks_dir): 
    index = 10000
  
    image_files = sorted(glob.glob(images_dir + "/*.mha"))
    mask_files  = sorted(glob.glob(masks_dir + "/*.mha"))
  
    num_images = len(image_files)

    for i in range(num_images):
        index += 1
        images   = sitk.ReadImage(image_files[i])
        images = sitk.GetArrayFromImage(images)
        masks   = sitk.ReadImage(mask_files[i])
        masks = sitk.GetArrayFromImage(masks)
        print(images.shape, masks.shape)

        d1, h,w = images.shape
        d2, h,w = masks.shape

        print(d1, d2)
        #input("HIT")
        d = min(d1, d2)
        for j in range(d):
          image = images[j,:,:]
          mask  = masks[j,:,:]
          if mask.any() >0:
            image *= 255
            image = self.normalize(image)
            colorized = self.colorize_mask(mask)                                      
            #colorized = mask*255                                       

            colorized = cv2.resize(colorized, self.RESIZE)

            filename = str(index) + "_" + str(j) + ".png"

            out_imagefilepath = os.path.join(output_images_dir, filename )   
            cv2.imwrite(out_imagefilepath, image)
            print("Savd {}".format(out_imagefilepath))

            out_maskfilepath = os.path.join(output_masks_dir, filename )   
            cv2.imwrite(out_maskfilepath, colorized)
            print("Savd {}".format(out_maskfilepath))
          else:
            print("Skipped")
         
        
if __name__ == "__main__":
  try:
     
    images_dir = "./Brain-Tumor/images/"   
    masks_dir = "./Brain-Tumor/masks/"   
 
    output_dir   = "./Aug-Brain-Tumor/"
 
    if os.path.exists(output_dir):
      shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    

   
    output_images_dir = os.path.join(output_dir, "images")  
    output_masks_dir  = os.path.join(output_dir, "masks")
  
    os.makedirs(output_images_dir)
    os.makedirs(output_masks_dir)

    generator = ImageMaskDatasetGenerator()

    generator.generate(images_dir,
                        masks_dir,
                        output_images_dir, 
                        output_masks_dir,)
    
 
  except:
    traceback.print_exc()