import cv2
import numpy as np

def detect(image: 'np.ndarray') -> 'np.ndarray':
    '''Detects red objects in the inputted image and circles them'''
    img = cv2.imread(image) # loads the image
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) # converts the image to HSV color space so that we can detect colors easily
    
    # defining the HSV bounds for red, which we can use to create a mask that will isolate only objects whose hsv values fall within this range (RED)
    lower_red = np.array([0, 120, 70]) # lower bound for red color in HSV
    upper_red = np.array([10, 255, 255]) # upper bound for red color in HSV

    # creates a mask that covers only red pixels
    mask = cv2.inRange(hsv, lower_red, upper_red)

    # finds contours in the mask, which allows us to determine the boundaries of the detected red areas
    contours = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0]

    # iterate through the contours and draw circles around the detected red objects
    for contour in contours:
        area = cv2.contourArea(contour) # calculates the area of the contour
        if area > 200: # only consider contours with an area greater than 200 pixels to avoid noise; originally set to 500, but 200 works better for detecting smaller red objects in the image
            (x, y), radius = cv2.minEnclosingCircle(contour) # finds the minimum enclosing circle for the contour
            # convert the center and radius to integers so we can draw the circle on the image
            center = (int(x), int(y))
            radius = int(radius)
            # draw the circle on the image; specifically drawing a green circle since green contrasts against red (so it is more visible)
            cv2.circle(img, center, radius, (0, 255, 0), 2)
    return img # returns the image with the detected red objects circled

if __name__ == "__main__":
    detected_image = detect("images/coral.jpg") # calling my function with an image of red coral underwater
    cv2.imshow('Detected Red Objects', detected_image) # displays the image with detected red objects
    cv2.waitKey(0) # waits for a key press to close the displayed image
    cv2.destroyAllWindows() # closes all OpenCV windows