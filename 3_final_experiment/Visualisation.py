r"""3D visualisation of the fish and the tank, using PyVista.
Visualiser gets tank bound from the model, then draws them in a box with an
arbitiarly chosen shallow depth. The fish stay on a flat plane in the middle of the tank, where z = 0
Faster the fish, more red their color. Slower, more blue.
There are functions for positions and headings that seem like they're extra to the model but they are required to
convert (x, y) tuples to 3D for plotting
Running the visualisation:
the environment has to have mesa, pyvista and numpy installed, and needs python 3.13 or older as pyvista is a VLK wrapper.
from shiner_model import GoldenShinersModel
from Visualisation import run_visualisation

model = GoldenShinersModel(n_fish=20), the model has to be initialized
run_visualisation(model)
"""

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap

# Smooth gradient from blue (slowest) through purple to red (fastest)
SPEED_COLORMAP = LinearSegmentedColormap.from_list("blue_red", ["blue", "red"])
FISH_SIZE_RATIO = 3 / 210 #2.1 meters waas the length of the real tank from the research papers, so the fish keep a relative ratio to that
TANK_DEPTH_RATIO = 0.05 #for the arbitiary depth of the tank. %5 of the length.
DARKEST_GRAY = 0.5 #Grey level (0 = black, 1 = white) of the darkest light stripe; the brightest is white

# Behaviour radii that get a slider: (model attribute, slider title). Sliders go from 0 to RADIUS_MAX.
PARAMETER_SLIDER = [("repulsion_radius", "Repulsion radius"),
                  ("orientation_radius", "Orientation radius"),
                  ("attraction_radius", "Attraction radius")]
RADIUS_MAX = 5.5

def to_3d(vectors, z):
    """For turning the 2 column position and direcitons into 3D by adding z = 0 later"""
    arr = np.array(vectors, dtype=float)
    if arr.size == 0:
        return np.zeros((0, 3))
    if arr.shape[1] == 2:
        arr = np.column_stack([arr, np.full(len(arr), z)])
    return arr

def positions(fishes):
    """Return an 3 column array with the position of every fish (fish with (x,y) for positions, placed at z = 0)."""
    positions = []
    for f in fishes:
        positions.append(f.position)
    return to_3d(positions, 0.0)

def headings(fishes):
    """Returns a 3 column array of unit vectors giving the direction of every fish. For later plotting
    Super slow fish (close to 0) get a heading for +1 to their x so the code doesn't do 0 division
    """
    directions = []
    for f in fishes:
        directions.append(f.direction)
    vectors = to_3d(directions, 0.0)
    norms = np.linalg.norm(vectors, axis=1)
    still = norms < 1e-12 #For vectors that are too close to 0
    vectors[still] = [1.0, 0.0, 0.0]
    norms[still] = 1.0
    return vectors / norms[:, None] #returning a unit vector as a heading for the triangle to be plotted later

def speeds(fishes):
    """Returns an array with the scalar speed of every fish, used to colour them."""
    speeds = []
    for f in fishes:
        speeds.append(f.speed)
    return np.array(speeds, dtype = float)

def tank_bounds(model):
    """Returning the tuple: (xmin, xmax, ymin, ymax, zmin, zmax). x and y are from the model bounds and z is purely arbitiary for
    3d visualisation purposes. Fish are always placed flat on a plane in the middle of the tank (half_depth)"""

    (xmin, xmax), (ymin, ymax) = np.asarray(model.bounds, dtype=float)[:2] #2 dimensional vector the boounds
    half_depth = max(xmax - xmin, ymax - ymin) * TANK_DEPTH_RATIO / 2 #half of the longest size of the tank
    return (xmin, xmax, ymin, ymax, -half_depth, half_depth) #- because the plane of fish are in the middle and are 0, hence the lower is negative

def light_floor(model, bounds):
    """Return a mesh for the tank floor shaded by the model's light: brightest = white, darkest = grey.
    Returning a mesh to the flood of the tank as shaded by the model's light. Brightest = white and the darkest reagions = DARKEST_GRAY
    The floor is split into thin horizontal rows; each row edge gets the brightness
    model.lightField.brightness(y), so it shows the same stripes and gradients the fish feel.
    """
    field = getattr(model, "lightField")
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    # Sample y finely, and exactly at the stripe boundaries so stripe edges stay sharp
    ys = np.linspace(ymin, ymax, 200) #Distributing the tank into 200 slices for a gradient look
    ys = np.unique(np.concatenate([ys, np.clip(field.y, ymin, ymax)]))
    light = np.asarray(field.brightness(ys), dtype=float) #The actual light value from the model

    # Scale brightness relative to the field where brightest = 1 which white and the darkest is DARKEST_GRAY
    span = light.max() - light.min()
    if span > 0: 
        relative = (light - light.min()) / span
    else:
        np.ones_like(light)#If there is no light, the whole thing becomes bright, hence the array of 1s.
    gray = DARKEST_GRAY + (1 - DARKEST_GRAY) * relative



    x_grid, y_grid = np.meshgrid([xmin, xmax], ys)
    floor = pv.StructuredGrid(x_grid, y_grid, np.full_like(x_grid, zmin))
    point_gray = np.interp(floor.points[:, 1], ys, gray) #Grey of each floor point based on that point's y
    floor["colors"] = np.column_stack([point_gray] * 3) #Multiplying by 3 because same values for red green and blue give gray
    return floor


class Visualiser: #Only required argument is the model, which should have bounds, model.agents with each position and direction, and step function
    """Opens a PyVista window and redraws the fish after every model step.
    Opens the pv window and redraws every frame.
    Model is the model simulation with the bounds, fish and the steo function as in the model implementation
    fish_size is the length of each triangle for fish, which by default is proportional to the tank.
    fps is the visualisation fps which is set to 8 by default because fish calculate every 0.125 seconds.
    speed_range : A tuple (slowest, fastest) where slow is blue and fast is red. defaulted to the model minimum and maximum speed.
    """

    def __init__(self, model, fish_size=None, fps=8, speed_range=None):
        self.model = model
        self.bounds = tank_bounds(model)

        #Fixed colour scale so a colour always means the same speed
        self.speed_range = [model.minimumSpeed, model.maximumSpeed]
        if speed_range != None:
            self.speed_range = list(speed_range)

        tank_length = max(self.bounds[1] - self.bounds[0], self.bounds[3] - self.bounds[2]) #extracting the maximum of given dimensions
        if fish_size != None:
            self.fish_size = fish_size
        else:
            self.fish_size = tank_length * FISH_SIZE_RATIO #If no fish size is provided, keeps fish at an acceptable size relative to the tank
        self.fps = fps
        self.step_count = 0

        #The fish are flat triangles placed on an x y plane in the middle of the tank
        self.fish_shape = pv.Triangle([[0.5, 0, 0], [-0.5, 0.3, 0], [-0.5, -0.3, 0]])
        self.plotter = pv.Plotter(window_size=(1000, 800))
        self.plotter.set_background("white")
        self.plotter.add_mesh(pv.Box(bounds=self.bounds).outline(), color="black", line_width=2)

        #Light stripes drawn on the bottom with turned off lighting for more obvious colors
        floor = light_floor(model, self.bounds)
        self.plotter.add_mesh(floor, scalars="colors", rgb=True, lighting=False)

        #Fish are colored by their "speed" values: blue = slowest, red = fastest
        self.fish_mesh = self.fishmesh()
        self.fish_actor = self.plotter.add_mesh(
            self.fish_mesh, scalars="speed", cmap=SPEED_COLORMAP, clim=self.speed_range,
            scalar_bar_args={"title": "speed", "color": "black", "vertical": True},
        )

        self.step_text = self.plotter.add_text("step 0", position="upper_left", font_size=10, color="black")
        self.add_paramsliders()
        self.plotter.view_vector((0, -0.6, 1), viewup=(0, 1, 0)) #Found the best view simply by trial and error
        self.plotter.reset_camera(bounds=self.bounds)

    def add_paramsliders(self):
        """Adds sliders to the bottom which when moved, directly rewrite the parameters on runtime, changing the behavior
        of the fish"""

        self.sliders = {}
        for i, (attribute, title) in enumerate(PARAMETER_SLIDER):
            left = 0.03 + i * 0.25 #Three sliders side by side, leaving room for the speed bar on the right
            self.sliders[attribute] = self.plotter.add_slider_widget(
                lambda value, attribute=attribute: self.set_radius(attribute, value),
                rng=[0.0, RADIUS_MAX], value=min(getattr(self.model, attribute), RADIUS_MAX), title=title,
                pointa=(left, 0.07), pointb=(left + 0.21, 0.07), style="modern",
                color="black", title_height=0.02, fmt="%.2f", interaction_event="always",
            )
            # Keep the handle its normal colour while dragging (VTK highlights it pink by default)
            rep = self.sliders[attribute].GetRepresentation()
            rep.GetSelectedProperty().SetColor(rep.GetSliderProperty().GetColor())

    def set_radius(self, attribute, value): #Called by the sliders
        setattr(self.model, attribute, float(value))

    def fishmesh(self): #One mesh with arrow glyp for every fish
        fishes = list(self.model.agents)
        cloud = pv.PolyData(positions(fishes))
        cloud["dir"] = headings(fishes)
        cloud["speed"] = fish_speeds = speeds(fishes) #Each point carries its fish's speed, copied onto its triangle by glyph
        return cloud.glyph(orient="dir", scale=False, factor=self.fish_size, geom=self.fish_shape)

    def update(self): #Change the drawing to the fish updated position
        self.fish_mesh.copy_from(self.fishmesh())
        self.fish_actor.mapper.scalar_range = self.speed_range
        self.step_text.SetText(2, f"step {self.step_count}")  #The 2 means upper left 

    def timer(self, steps): #Steps isnt used but is required as an argument by pv
        self.model.step()
        self.step_count += 1
        self.update()

    def run(self, steps=None):#The fish are drawn until the window is closed
        if steps != None:
            max_steps = steps
        else:
            max_steps = 10**9  #If no limit then runs for very long
        self.plotter.add_timer_event(max_steps=max_steps, duration=int(1000 / self.fps), callback=self.timer)
        self.plotter.iren.initialize() ##trying to fix visualisation stuck at step 0
        self.plotter.show()


def run_visualisation(model, **args): #To conviniently run the visualizer. **args is basically a dictionary for python to collect given arguments, ** unpacks it.
    Visualiser(model, **args).run()

#This was to try it out
if __name__ == "__main__":
    # Demo: run the shiner model with its own default size and light field.
    from shiner_model import GoldenShinersModel

    demo_model = GoldenShinersModel(n_fish=20)
    run_visualisation(demo_model)
