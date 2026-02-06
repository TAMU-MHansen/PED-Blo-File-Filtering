import cv2
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk, ImageFilter, ImageOps
import numpy as np
import requests

# --- UPDATED IMPORTS ---
import pyxem as pxm  # Replaces pixstem
from hyperspy.api import load
import hyperspy.api as hs
import rsciio
import rsciio.blockfile

# --- SCIPY UPDATE FOR PYTHON 3.13 ---
# "filters" was removed from scipy.ndimage in recent versions
from scipy.ndimage import gaussian_filter, median_filter
from scipy.signal import medfilt
from multiprocessing import Pool
from tqdm.auto import tqdm
from skimage.restoration import denoise_wavelet, denoise_bilateral, denoise_tv_bregman, denoise_tv_chambolle
from skimage import exposure
from skimage.morphology import reconstruction, ball, disk
from skimage.filters import rank
from cv2_rolling_ball import subtract_background_rolling_ball
import pywt
import time
import gc
import matplotlib.pyplot as plt

# declaring global variables used between functions
file = None
selected_points = None
input_file_path = None


# prompts file dialog for user to select file
def load_file():
    global file, input_file_path
    label3['text'] = "Loading file...\n"
    input_file_path = filedialog.askopenfilename()
    root.update()

    # Loading file and error catching
    try:
        # --- UPDATED LOADING LOGIC ---
        # Pixstem wrapper is deprecated. pyxem registers plugins automatically with hs.load
        file = hs.load(input_file_path)
        
        # We ensure it is treated as a generic Signal2D or Diffraction2D for array access
        # If pyxem is installed, this usually loads as a Diffraction2D signal automatically.
        
        label3['text'] = label3['text'] + "File loaded.\n"
    except ValueError:
        label3['text'] = label3['text'] + "Please select a file and try again.\n"
    except OSError:
        label3['text'] = label3['text'] + "Error loading. Please check the file path and try again.\n"
    except Exception as e:
        # Added generic catch to see specific HyperSpy 2.0 errors if they occur
        print(e)
        label3['text'] = label3['text'] + f"Error: {e}\n"


# creates the virtual brightfield image to navigate the dataset
def create_brightfield_image(stem_file):
    # creates equal sized # of sections to take the center of the image
    sections = 2
    # stem_file.data accesses the numpy array underlying the HyperSpy signal
    image_length = len(stem_file.data[0][0])
    section_size = image_length / sections
    section1 = int((image_length / 2) - (section_size / 2))
    section2 = int((image_length / 2) + (section_size / 2))

    # Creates the brightfield image by slicing the center section of all images in the block file and averaging it for
    # their respective pixel value in the 4D array.
    brightfield_img = [[]]
    temp_array = None
    for i in tqdm(range(len(stem_file.data))):
        for j in range(len(stem_file.data[i])):
            # creates a horizontal slice of the image and applies auto contrast to create a more distinct image
            # Auto contrast significantly increases computational time
            temp_img = Image.fromarray(np.array(stem_file.data[i][j], dtype='uint8'))
            temp_img = ImageOps.autocontrast(temp_img, cutoff=1)

            temp_slice = np.array(temp_img)[section1:section2]

            # refines to slice to be a square
            for r in range(len(temp_slice)):
                temp_array = temp_slice[r][section1:section2]

            # takes the average value of the pixels in the slice as adds them to the brightfield image
            brightfield_img[i].append(int(np.round(np.mean(np.asarray(temp_array)))))
        if i != len(stem_file.data) - 1:
            brightfield_img.append([])
    brightfield_img = np.array(brightfield_img, dtype='uint8')
    brightfield_img = 255 - brightfield_img
    brightfield_img = Image.fromarray(brightfield_img)
    brightfield_img_arr = np.array(brightfield_img)
    brightfield_img.save('virtual brightfield image.jpeg', format='jpeg')
    return brightfield_img_arr


# function optimized for multiprocessing, given a data variable with an image and processing parameters in a list
def multiprocessing_filter(data):
    filter_type = data[1][0]
    radius = data[1][1]
    gamma = data[1][2]
    post_filter_type = data[1][4]
    post_radius = data[1][5]

    # checks if auto contrast is applied to the data and assigns variables as needed
    if data[1][3] != (0, 0):
        lower = data[1][3][0]
        upper = data[1][3][1]
    img_array = data[0]

    # processes the image data using the passed parameters
    img_array = filter_method(img_array, filter_type, radius)

    # post filter and gamma auto contrasting if the parameters exist
    if data[1][3] != (0, 0):
        pil_img = Image.fromarray(img_array)
        img_array = ImageOps.autocontrast(pil_img, cutoff=(lower, upper))
        img_array = np.array(img_array, dtype='uint8')

    img_array = filter_method(img_array, post_filter_type, post_radius)

    # post filter gamma correction
    if gamma != 1:
        img_array = gamma_correction(img_array, gamma)

    return img_array


# applies the correct filter method with the given parameters based on the passed denoise_method
def filter_method(image, denoise_method, radius):
    global file
    filtered_image = image
    if denoise_method == 'None':
        filtered_image = image
    elif denoise_method == 'Gaussian':
        radius = int(radius)
        filtered_image = gaussian_filter(image, radius)
    elif denoise_method == 'Non Local Means':
        radius = int(radius)
        filtered_image = cv2.fastNlMeansDenoising(image, h=radius)
    elif denoise_method == 'Rolling Ball Correction':
        filtered_image, background = np.array(subtract_background_rolling_ball(image, radius, light_background=False,
                                                                               use_paraboloid=False, do_presmooth=True))
    elif denoise_method == 'CLAHE':
        filtered_image = np.array(clahe_normalization(image, radius))
    elif denoise_method == 'Automatic CLAHE':
        filtered_image = np.array(automatic_clahe(image))
    elif denoise_method == 'Automatic Histogram Adjustment':
        filtered_image = np.array(automatic_hist_adjust(image))
    elif denoise_method == 'Regional Maxima':
        filtered_image = np.array(regional_maxima(image, radius), dtype='uint8')
    elif denoise_method == 'Adaptive Histogram Equalization':
        filtered_image = np.array(exposure.equalize_adapthist(image, clip_limit=radius)*255, dtype='uint8')
    elif denoise_method == 'Local Histogram Equalization':
        neighborhood = disk(radius)
        filtered_image = np.array(rank.equalize(image, footprint=neighborhood), dtype='uint8')
    elif denoise_method == 'Global Histogram Equalization':
        filtered_image = np.array(exposure.equalize_hist(image)*255, dtype='uint8')
    elif denoise_method == 'Centered Mask':
        filtered_image = centered_mask(image, radius)
    elif denoise_method == 'Normalize':
        filtered_image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    elif denoise_method == 'Contrast Stretching':
        p2, pr = np.percentile(image, (2, radius))
        filtered_image = np.array(exposure.rescale_intensity(image, in_range=(p2, pr)), dtype='uint8')
    elif denoise_method == 'Median':
        radius = int(radius)
        filtered_image = medfilt(image, radius)
    elif denoise_method == 'Rescale':
        img_copy = image.copy()
        filtered_image = resize_image(img_copy, radius)
    elif denoise_method == 'FFT':
        filtered_image = np.array(remove_vertical_streaks_fft(image), dtype='uint8')
    elif denoise_method == 'Morphological Top Hat':
        filtered_image = np.array(remove_vertical_streaks_morphology(image, kernel_length=int(radius)), dtype='uint8')
    elif denoise_method == 'Vertical Median Estimation':
        filtered_image, background_streaks = np.array(clean_vertical_streaks_local(image, kernel_height=int(radius)), dtype='uint8')
    elif denoise_method == 'Vertical Median Estimation Global':
        filtered_image = np.array(clean_vertical_streaks_global(image), dtype='uint8')
    elif denoise_method == 'Vertical Median Estimation Wavelet':
        filtered_image = np.array(clean_vertical_streaks_wavelet(image, wavelet='db9', sigma=int(radius)), dtype='uint8')
    return filtered_image


# rescales the image based on the given scale factor from 0-1
def resize_image(input_image, img_scale):
    width = int(input_image.shape[1] * img_scale)
    height = int(input_image.shape[0] * img_scale)
    dim = (width, height)
    scaled_image = cv2.resize(input_image, dim)
    return scaled_image


def centered_mask(image, radius):
    center = (int(len(image[0])/2), int(len(image)/2))
    mask = np.zeros(image.shape, dtype=np.uint8)
    mask = cv2.circle(mask, center, int(radius), (255, 255, 255), -1)
    image = cv2.bitwise_and(image, mask)
    return image


def regional_maxima(image, h):
    seed = image - h
    mask = image
    dilated = reconstruction(seed, mask, method='dilation')
    image = image - dilated
    return image


def clahe_normalization(image, radius):
    clahe = cv2.createCLAHE(clipLimit=radius, tileGridSize=(4, 4))
    image = clahe.apply(image)
    return image


# no user-input parameter
def automatic_clahe(image):
    avg_val = np.average(image)
    clip_lim = round(30.0 / avg_val) + 1
    clahe = cv2.createCLAHE(clipLimit=clip_lim, tileGridSize=(4, 4))
    image = clahe.apply(image)
    return image


# no user-input parameter
def automatic_hist_adjust(image):
    avg_val = np.average(image)
    for i in range(len(image)):
        for j in range(len(image[0])):
            val = image[i][j]
            val = val * (255 / (2 * avg_val + 40)) - avg_val
            if val > 255:
                val = 255
            if val < 0:
                val = 0
            image[i][j] = val
    return image


# FFT
def remove_vertical_streaks_fft(img):
   
    # 2. Perform FFT
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    
    # 3. Create a mask for the horizontal line
    # Vertical streaks in image = Horizontal line in FFT (along the X-axis of the spectrum)
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    
    # We set the center row to zero (notch filter)
    # However, we MUST preserve the DC component (center pixel) 
    # or the image average brightness will become zero (black).
    dc_component = fshift[crow, ccol] 
    
    # Mask width: usually 1 or small number of pixels is enough for strict vertical noise
    fshift[crow, :] = 0 
    
    # Restore the DC component
    fshift[crow, ccol] = dc_component
    
    # 4. Inverse FFT
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    
    return img_back


def remove_vertical_streaks_morphology(img, kernel_length=30):
    # Define a kernel that matches the NOISE shape (vertical line)
    # The length (30 here) should be longer than your diffraction dots 
    # but shorter than the image height.
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_length))
    
    # "Opening" = Erode then Dilate. 
    # With a vertical kernel, this removes anything NOT a vertical line (i.e., removes dots)
    detected_streaks = cv2.morphologyEx(img, cv2.MORPH_OPEN, vertical_kernel)
    
    # Subtract the streaks from the original image
    # We use subtract to handle 8-bit saturation (avoids negative numbers wrapping around)
    clean_img = cv2.subtract(img, detected_streaks)
    
    return clean_img


def clean_vertical_streaks_local(img, kernel_height=51):  
    # 2. Estimate the vertical noise pattern
    # We use a kernel that is 1 pixel wide and 'kernel_height' pixels tall.
    # The height must be larger than your largest diffraction spot (approx 20-30px)
    # but smaller than the image height.
    background_streaks = median_filter(img, size=(kernel_height, 1))
    
    # 3. Subtract the background from the original
    # Convert to float to avoid underflow (negative numbers), then clip back to 8-bit
    img_float = img.astype(np.float32)
    bg_float = background_streaks.astype(np.float32)
    
    cleaned = img_float - bg_float
    
    # Normalize or Clip to keep valid range
    cleaned = np.clip(cleaned, 0, 255).astype(np.uint8)
    
    return cleaned, background_streaks


def clean_vertical_streaks_global(img):   
    # 1. Calculate the median value of each column (axis 0 = rows)
    # This creates a 1D array of length = image width
    column_profiles = np.median(img, axis=0)
    
    # 2. Broadcast this 1D array back into a 2D image
    # This represents the "infinite vertical streaks"
    noise_map = np.tile(column_profiles, (img.shape[0], 1))
    
    # 3. Subtract
    img_float = img.astype(np.float32)
    cleaned = img_float - noise_map
    
    # 4. Rescale/Normalize
    # Because we subtracted the median, the background is now approx 0.
    # We might want to add a small constant (e.g., 10) so it's not pure black
    cleaned = cleaned + 10 
    cleaned = np.clip(cleaned, 0, 255).astype(np.uint8)
    
    return cleaned


def clean_vertical_streaks_wavelet(img, wavelet='db5', level=4, sigma=3):
    """
    Removes vertical streaks using Wavelet-Fourier destriping.
    
    Args:
        image_path (str): Path to image.
        wavelet (str): Wavelet type (db5, sym4, coif3 are good for smooth features).
        level (int): Decomposition level. Higher = treats broader streaks.
        sigma (int): Damping factor. 
                     Small sigma (1-5) removes only very straight, long lines.
                     Larger sigma removes "wobbly" or shorter lines but risks blurring spot edges.
    """
    # 1. Load Image
    img_float = img.astype(float)

    # 2. Wavelet Decomposition
    # Decompose the image into multiple levels of resolution
    coeffs = pywt.wavedec2(img_float, wavelet, level=level)
    
    # coeffs[0] is the Approximation (LL) - we leave this alone to preserve brightness/contrast
    # coeffs[1:] are the Details (tuples of LH, HL, HH) at each level
    
    coeffs_filtered = [coeffs[0]] # Start with original approximation
    
    for i in range(1, len(coeffs)):
        # LH = Vertical Details (Sensitive to Horizontal changes, Vertical smoothing)
        # HL = Horizontal Details
        # HH = Diagonal Details
        (LH, HL, HH) = coeffs[i]
        
        # 3. FFT on the Vertical Detail (LH) band
        # We want to remove "low frequency" vertical components from this band.
        # In the LH subband, vertical streaks appear as horizontal lines in the FFT.
        f_shift = np.fft.fftshift(np.fft.fft2(LH))
        
        rows, cols = f_shift.shape
        crow = rows // 2
        
        # 4. Create a Gaussian Damping Mask
        # We dampen frequencies close to the horizontal midline of the spectrum.
        # This midline represents features that don't change vertically (i.e., streaks).
        y = np.arange(rows)
        # Gaussian notch filter: 0 at the center, 1 at the edges
        damp_factor = 1 - np.exp(-((y - crow)**2) / (2 * sigma**2))
        
        # Reshape to apply to all columns
        mask = damp_factor[:, np.newaxis]
        
        # Apply mask
        f_shift_filtered = f_shift * mask
        
        # 5. Inverse FFT to get cleaned LH band
        LH_filtered = np.fft.ifft2(np.fft.ifftshift(f_shift_filtered)).real
        
        # Reassemble the tuple
        coeffs_filtered.append((LH_filtered, HL, HH))

    # 6. Wavelet Reconstruction
    clean_img = pywt.waverec2(coeffs_filtered, wavelet)
    
    # Clip to valid range
    clean_img = np.clip(clean_img, 0, 255).astype(np.uint8)
    
    return clean_img


# Adjusts the given image based on the passed gamma value.
def gamma_correction(image, gamma):
    def adjust_gamma(img):
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(img, table)

    # apply gamma correction and show the images
    adjusted = adjust_gamma(image)
    image = adjusted
    return image


# Uses OpenCV blob detection to try to find blobs in the diffraction pattern. min_area adjustable based on pattern size
def blob_detection(image, scale=1, min_area=50):
    # invert image for better detection
    image = 255 - image
    params = cv2.SimpleBlobDetector_Params()

    # Change thresholds
    params.minThreshold = 0
    params.maxThreshold = 255
    params.thresholdStep = 1
    params.minRepeatability = 1
    # params.filterByColor = 255

    # Filter by Area.
    params.filterByArea = True
    params.minArea = min_area
    # might be able to scale the min area to the center most dot based on the
    # input image magnification, scale, resolution

    # Filter by Circularity
    params.filterByCircularity = True
    params.minCircularity = 0.5

    # Filter by Convexity
    params.filterByConvexity = True
    params.minConvexity = 0.7

    # Filter by Inertia
    params.filterByInertia = True
    params.minInertiaRatio = 0.1

    # Create a detector with the parameters
    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(image)
    # Invert image for better detection
    invert_input = 255 - image
    # Draws the detected blob circles onto the image
    im_with_keypoints = cv2.drawKeypoints(invert_input, keypoints, np.array([]), (255, 0, 0),
                                          cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    combined_img = np.array(im_with_keypoints)
    return combined_img


# Main Analysis window
def start_analysis():
    global file, selected_points
    label3['text'] = label3['text'] + "Generating virtual bright-field image, this may take a few seconds\n"
    frame.update()
    if file is not None:
        # Previews the diffraction pattern at the selected point using the given parameters
        def preview_point(point):
            # assigning user parameters to variables
            print(point)
            radius = float(radius_value.get('1.0', 'end-1c'))
            filter_type = filter_clicked.get()
            gamma = float(gamma_value.get('1.0', 'end-1c'))
            post_radius = float(post_radius_value.get('1.0', 'end-1c'))
            post_filter_type = post_filter_clicked.get()


            # copies the point data to avoid altering the main data
            img_point = file.data[point[1]][point[0]].copy()
            filter_preview_img = filter_method(img_point, filter_type, radius)

            # auto contrast processing if checkbox enabled
            if cb_var.get():
                lower = int(cv_lower.get('1.0', 'end-1c'))
                upper = int(cv_upper.get('1.0', 'end-1c'))
                pil_img = Image.fromarray(filter_preview_img)
                filter_preview_img = ImageOps.autocontrast(pil_img, cutoff=(lower, upper))
                filter_preview_img = np.array(filter_preview_img)

            # secondary post filtering
            filter_preview_img = filter_method(filter_preview_img, post_filter_type, post_radius)

            # gamma processing
            if gamma != 1.0:
                filter_preview_img = gamma_correction(filter_preview_img, gamma)

            # blob detection if checkbox enabled
            if cp_blob.get():
                min_area = int(min_area_value.get('1.0', 'end-1c'))
                filter_preview_img = blob_detection(filter_preview_img, min_area=min_area)
                filter_preview_img = Image.fromarray(filter_preview_img, mode='RGB')

            # If the data is an array, converts it to a PIL Image due to potential conflicts with blob RGB and Grayscale
            if isinstance(filter_preview_img, np.ndarray):
                filter_preview_img = Image.fromarray(filter_preview_img)

            # resizes the image to fit the canvas and replace the current image with an updated filtered image
            filter_preview_img = filter_preview_img.resize((400, 400))
            filter_preview_img = ImageTk.PhotoImage(image=filter_preview_img)
            r.filter_preview_img = filter_preview_img
            filtered_canvas.itemconfigure(filtered_img_preview, image=filter_preview_img)

        def get_mouse_xy(event):
            global selected_points, file
            nonlocal brightfield_img_arr, img_x, img_y

            # get the mouse click position depending on the image shape due to resize scaling in rectangular images
            if img_x > img_y:
                point = (int(event.x * img_x / 400), int(event.y * img_x / 400))
            elif img_x < img_y:
                point = (int(event.x * img_y / 400), int(event.y * img_y / 400))
            else:
                point = (int(event.x * img_x / 400), int(event.y * img_y / 400))

            # displays selected diffraction pattern from .blo file
            preview_img = np.asarray(file.data[point[1]][point[0]])
            preview_img = Image.fromarray(preview_img).resize((400, 400))
            preview_img = ImageTk.PhotoImage(image=preview_img)
            r.preview_img = preview_img
            c2.itemconfigure(point_img, image=preview_img)

            r.point = point
            confirm_button.configure(command=lambda: preview_point(point))
            r.update()

        # processes the entire dataset for filtering with the given user parameters
        def filter_file():
            global file, input_file_path
            # assigns user parameters to variables
            radius = float(radius_value.get('1.0', 'end-1c'))
            filter_type = filter_clicked.get()
            gamma = float(gamma_value.get('1.0', 'end-1c'))
            post_radius = float(post_radius_value.get('1.0', 'end-1c'))
            post_filter_type = post_filter_clicked.get()

            print(f"Saving with parameters: Filter={filter_type}, Radius={radius}, Gamma={gamma}, Post-Filter={post_filter_type}, Post-Radius={post_radius}")

            if cb_var.get():
                lower = int(cv_lower.get('1.0', 'end-1c'))
                upper = int(cv_upper.get('1.0', 'end-1c'))
            else:
                lower = 0
                upper = 0

            file_array = np.zeros(np.array(file.data).shape, dtype='uint8')
            # creates a list for multiprocessing to pass each process the image and filter parameters
            multiprocessing_list = [[]]
            index = 0
            for y in range(len(file.data)):
                for x in range(len(file.data[y])):
                    multiprocessing_list.append([])
                    multiprocessing_list[index].append(file.data[y][x])
                    multiprocessing_list[index].append([filter_type, radius, gamma, (lower, upper), post_filter_type,
                                                        post_radius])
                    index += 1
            del multiprocessing_list[-1]
            results = []
            pool = Pool(processes=None)
            # runs the desired filtering method on all the images in the array
            # Processes fast but uses a lot of memory, can remove multiprocessing for reduced memory usage at the
            # cost of speed
            for output in tqdm(pool.imap(multiprocessing_filter, multiprocessing_list),
                                    total=len(multiprocessing_list)):
                results.append(output)
                pass

            pool.close()
            pool.join()

            # plt.figure(figsize=(6, 6))
            # # We use vmin/vmax to force the plot to show raw intensity, preventing auto-scaling
            # plt.imshow(results[10750], cmap='gray', vmin=0, vmax=255)
            # plt.show()

            # 3. RECONSTRUCTION (The first "Hang")
            print("Reassembling data array from chunks... (This may freeze for 10-30s)", flush=True)
            t0 = time.time()

            # inspect_pixel(np.array(file, dtype='uint8'), 50, 50)

            # Dimensions (Assuming no rescale based on previous conversation)
            file_y, file_x = file.data.shape[0], file.data.shape[1]
            img_h, img_w = file.data.shape[2], file.data.shape[3]

            try:
                # We explicitly force the dtype to uint8 to prevent memory ballooning
                file_array = np.array(results, dtype='uint8').reshape((file_y, file_x, img_h, img_w))
            except Exception as e:
                print(f"FAILED during array reconstruction: {e}")
                return
            
            # Delete results to free up RAM immediately
            del results
            print(f"Reassembly done in {time.time() - t0:.1f}s.", flush=True)

            # 4. PREPARING METADATA
            print("Preparing metadata...", flush=True)

            # stem_file_array = hs.signals.Signal2D(file_array)
            # # inspect_pixel(file_array, 50, 50)

            # # Load the original file structure (non-lazy to ensure we get the dicts)
            # orig_file_struct = rsciio.blockfile.file_reader(input_file_path, lazy=False)
            
            # # Extract the dictionaries we need
            # original_axes = orig_file_struct[0]['axes']
            # original_meta = orig_file_struct[0]['metadata']
            
            # # CORRECT METHOD: Pass axes and metadata during creation
            # stem_file_array = hs.signals.Signal2D(
            #     file_array, 
            #     axes=original_axes, 
            #     metadata=original_meta
            #     )
            
            # Connor's saving method
            stem_file_array = file.deepcopy()
            stem_file_array.data = np.ascontiguousarray(file_array)  # Ensure data is contiguous for saving
            

            del file_array  # Free up memory immediately after creating the signal
            # Construct filename
            file_name = input_file_path[:-4]
            if filter_type != 'None': file_name += f'_{filter_type}_r{radius}'
            if gamma != 1: file_name += f'_g{gamma}'
            if cb_var.get(): file_name += f'_ac({lower},{upper})'
            if post_filter_type != 'None': file_name += f'_{post_filter_type}_r{post_radius}'
            save_path = file_name + '.blo'

            # 5. SAVING (The second "Hang")
            print(f"Writing to disk at: {save_path}", flush=True)
            print("DO NOT CLOSE. The kernel will appear hung while writing...", flush=True)
            t0 = time.time()
            
            # Actual save
            stem_file_array.save(save_path, overwrite=True)
            
            print(f"Save successful! Write time: {time.time() - t0:.1f}s", flush=True)
            del stem_file_array
            gc.collect()
            # Update GUI label if it exists
            try:
                label3['text'] = label3['text'] + "Filtered file saved.\n"
                
            except:
                pass
            
            return
        

        # main window
        r = tk.Toplevel(root)
        r.title('')

        canvas_height = 800
        canvas_width = 1500
        c = tk.Canvas(r, height=canvas_height, width=canvas_width)
        c.pack()

        f = tk.Frame(r, bg='#FFFFFF')
        f.place(relwidth=1, relheight=1)

        brightfield_img_arr = create_brightfield_image(file)
        img_x = len(brightfield_img_arr[0])
        img_y = len(brightfield_img_arr)
        # adjusts the image size to scale up to 400 based on the aspect ratio of the virtual bright-field image.
        if img_x > img_y:
            tk_image = Image.fromarray(brightfield_img_arr).resize((400, int((img_y / img_x) * 400)))
        elif img_x < img_y:
            tk_image = Image.fromarray(brightfield_img_arr).resize((int((img_x / img_y) * 400), 400))
        else:
            tk_image = Image.fromarray(brightfield_img_arr).resize((400, 400))

        # canvas for the virtual brightfield image

        if img_x > img_y:
            c1 = tk.Canvas(r, width=400, height=int((img_y / img_x) * 400))
        elif img_x < img_y:
            c1 = tk.Canvas(r, width=int((img_x / img_y) * 400), height=400)
        else:
            c1 = tk.Canvas(r, width=400, height=400)

        c1.place(relx=0.05, anchor='nw')
        tk_image = ImageTk.PhotoImage(image=tk_image)
        c1.create_image(0, 0, anchor='nw', image=tk_image)
        c1.bind('<Button-1>', get_mouse_xy)

        # canvas for preview diffraction pattern
        c2 = tk.Canvas(r, width=400, height=400)
        c2.place(relx=0.5, anchor='n')
        point_img = c2.create_image(0, 0, anchor='nw', image=None)

        filtered_canvas = tk.Canvas(r, width=400, height=400)
        filtered_canvas.place(relx=0.95, anchor='ne')
        filtered_img_preview = filtered_canvas.create_image(0, 0, anchor='nw', image=None)

        # Image texts
        brightfield_text = tk.Label(f, text='Virtual Bright-Field Image', bg='#FFFFFF', font=('Calibri', 20), fg='#373737')
        brightfield_text.place(relx=0.09, rely=0.50)

        orig_text = tk.Label(f, text='Original Image', bg='#FFFFFF', font=('Calibri', 20), fg='#373737')
        orig_text.place(relx=0.45, rely=0.50)

        filtered_text = tk.Label(f, text='Filtered Image', bg='#FFFFFF', font=('Calibri', 20), fg='#373737')
        filtered_text.place(relx=0.77, rely=0.50)

        # interactive buttons
        confirm_button = tk.Button(f, text='Preview', bg='#F3F3F3', font=('Calibri', 20), highlightthickness=0,
                                   bd=0, activebackground='#D4D4D4', activeforeground='#252525',
                                   command=lambda: preview_point(None), pady=0.02, fg='#373737', borderwidth='2',
                                   relief="groove")
        confirm_button.place(relx=0.40, rely=0.88, relwidth=0.20, relheight=0.07)

        # Filter File button
        analyze_button = tk.Button(f, text='Filter .blo File', bg='#F3F3F3', font=('Calibri', 20), highlightthickness=0,
                                   bd=0, activebackground='#D4D4D4', activeforeground='#252525',
                                   command=lambda: filter_file(), pady=0.02, fg='#373737', borderwidth='2',
                                   relief="groove")
        analyze_button.place(relx=0.65, rely=0.88, relwidth=0.20, relheight=0.07)

        # filtering parameters buttons, labels, and text boxes
        filter_label = tk.Label(f, text='Filtering Method', bg='#FFFFFF', font=('Calibri', 20), fg='#373737')
        filter_label.place(relx=0.05, rely=0.60)
        filter_options = ['None', 'Gaussian', 'Non Local Means', 'Rolling Ball Correction', 'CLAHE',
                          'Automatic CLAHE', 'Automatic Histogram Adjustment', 'Adaptive Histogram Equalization',
                          'Regional Maxima', 'Local Histogram Equalization', 'Global Histogram Equalization',
                          'Centered Mask', 'Normalize', 'Median', 'Contrast Stretching', 'Rescale', 'FFT', 'Morphological Top Hat',
                          'Vertical Median Estimation', 'Vertical Median Estimation Global', 'Vertical Median Estimation Wavelet']
        filter_clicked = tk.StringVar()
        filter_clicked.set(filter_options[0])
        filter_dropdown = tk.OptionMenu(f, filter_clicked, *filter_options)
        filter_dropdown.place(relx=0.18, rely=0.60, relwidth=0.14, relheight=0.05)

        radius_text = tk.Label(f, text='Filtering Value', bg='#FFFFFF', font=('Calibri', 20), fg='#373737')
        radius_text.place(relx=0.05, rely=0.67)
        radius_value = tk.Text(f, bg='#FFFFFF', font=('Calibri', 20), fg='#373737', wrap='none')
        radius_value.place(relx=0.18, rely=0.67, relwidth=0.14, relheight=0.05)
        radius_value.insert('1.0', '3')

        gamma_label = tk.Label(f, text='Gamma Value', bg='#FFFFFF', font=('Calibri', 20), fg='#373737')
        gamma_label.place(relx=0.05, rely=0.74)
        gamma_value = tk.Text(f, bg='#FFFFFF', font=('Calibri', 20), fg='#373737', wrap='none')
        gamma_value.place(relx=0.18, rely=0.74, relwidth=0.14, relheight=0.05)
        gamma_value.insert('1.0', '1.0')

        cb_var = tk.BooleanVar()
        contrast_cb = tk.Checkbutton(f, text='Auto contrast?', bg='#FFFFFF', fg='#373737', font=('Calibri', 20),
                                     variable=cb_var, onvalue=True, offvalue=False)
        contrast_cb.place(relx=0.38, rely=0.60, relwidth=0.15, relheight=0.05)
        contrast_label = tk.Label(f, text='Contrast Cutoffs (lower, upper)', bg='#FFFFFF', font=('Calibri', 20),
                                  fg='#373737')
        contrast_label.place(relx=0.55, rely=0.60)
        cv_lower = tk.Text(f, bg='#FFFFFF', font=('Calibri', 20), fg='#373737', wrap='none')
        cv_lower.place(relx=0.80, rely=0.60, relwidth=0.05, relheight=0.05)
        cv_lower.insert('1.0', '1')
        cv_upper = tk.Text(f, bg='#FFFFFF', font=('Calibri', 20), fg='#373737', wrap='none')
        cv_upper.place(relx=0.86, rely=0.60, relwidth=0.05, relheight=0.05)
        cv_upper.insert('1.0', '1')

        cp_blob = tk.BooleanVar()
        blob_cb = tk.Checkbutton(f, text='Detect Blobs?', bg='#FFFFFF', fg='#373737', font=('Calibri', 20),
                                 variable=cp_blob, onvalue=True, offvalue=False)
        blob_cb.place(relx=0.38, rely=0.65, relwidth=0.15, relheight=0.05)
        min_area_label = tk.Label(f, text='Blob min. area', bg='#FFFFFF', font=('Calibri', 20),
                                  fg='#373737')
        min_area_label.place(relx=0.55, rely=0.65)
        min_area_value = tk.Text(f, bg='#FFFFFF', font=('Calibri', 20), fg='#373737', wrap='none')
        min_area_value.place(relx=0.70, rely=0.65, relwidth=0.05, relheight=0.05)
        min_area_value.insert('1.0', '50')

        post_filter_label = tk.Label(f, text='Post Filtering Method', bg='#FFFFFF', font=('Calibri', 20), fg='#373737')
        post_filter_label.place(relx=0.38, rely=0.70)
        post_filter_clicked = tk.StringVar()
        post_filter_clicked.set(filter_options[0])
        post_filter_dropdown = tk.OptionMenu(f, post_filter_clicked, *filter_options)
        post_filter_dropdown.place(relx=0.60, rely=0.70, relwidth=0.14, relheight=0.05)

        post_radius_text = tk.Label(f, text='Post Filtering Value', bg='#FFFFFF', font=('Calibri', 20), fg='#373737')
        post_radius_text.place(relx=0.38, rely=0.75)
        post_radius_value = tk.Text(f, bg='#FFFFFF', font=('Calibri', 20), fg='#373737', wrap='none')
        post_radius_value.place(relx=0.60, rely=0.75, relwidth=0.14, relheight=0.05)
        post_radius_value.insert('1.0', '3')

        r.mainloop()

    else:
        label3['text'] = "Please select a file and try again.\n"


if __name__ == "__main__":
    HEIGHT = 700
    WIDTH = 800

    root = tk.Tk()
    root.title('')

    canvas = tk.Canvas(root, height=HEIGHT, width=WIDTH)
    canvas.pack()
    frame = tk.Frame(root, bg='#FFFFFF')
    frame.place(relwidth=1, relheight=1)

    # TAMU MSEN logo
    try:
        url = 'https://github.com/TAMU-Xie-Group/PED-Strain-Mapping/blob/main/msen.png?raw=true'
        msen_image = Image.open(requests.get(url, stream=True).raw)
        msen_image = msen_image.resize((200, 40))
        msen_image = ImageTk.PhotoImage(msen_image)
        label1 = tk.Label(frame, image=msen_image, bg='#FFFFFF')
        label1.place(relx=0.05, rely=0.05, anchor='w')
    except:
        print('Error: no internet connection for TAMU MSEN logo')

    # Menu Label
    label2 = tk.Label(frame, text='Block File Filtering', bg='#FFFFFF', font=('Times New Roman', 40), fg='#373737')
    label2.place(relx=0.15, rely=0.1, relwidth=0.7, relheight=0.1)

    # Text Output box
    label3 = tk.Message(frame, bg='#F3F3F3', font=('Calibri', 15), anchor='nw', justify='left', highlightthickness=0,
                        bd=0, width=1500, fg='#373737', borderwidth=2, relief="groove")
    label3['text'] = "This program was designed by Marcus Hansen.\n"
    label3.place(relx=0.1, rely=0.54, relwidth=0.8, relheight=0.32)

    # Entry box
    entry = tk.Entry(frame, bg='#F3F3F3', font=('Calibri', 15), justify='left', highlightthickness=0,
                     bd=0, width=1500, fg='#373737', borderwidth=2, relief="groove")
    entry.place(relx=0.1, rely=0.88, relwidth=0.8, relheight=0.05)

    # Buttons
    button = tk.Button(frame, text='Load File', bg='#F3F3F3', font=('Calibri', 20), highlightthickness=0, bd=0,
                       activebackground='#D4D4D4', activeforeground='#252525',
                       command=lambda: load_file(), pady=0.02, fg='#373737', borderwidth='2',
                       relief="groove")
    button.place(relx=0.29, rely=0.22, relwidth=0.42, relheight=0.05)

    button1 = tk.Button(frame, text='Filtering Preview', bg='#F3F3F3', font=('Calibri', 20), highlightthickness=0, bd=0,
                        activebackground='#D4D4D4', activeforeground='#252525',
                        command=lambda: start_analysis(), pady=0.02, fg='#373737', borderwidth='2',
                        relief="groove")
    button1.place(relx=0.29, rely=0.28, relwidth=0.42, relheight=0.05)

    root.mainloop()