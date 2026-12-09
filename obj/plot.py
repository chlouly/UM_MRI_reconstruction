#####################################################################################
#                                                                                   #
#   Plotting Functionality                                                          #
#                                                                                   #
#   University of Michigan                                                          #
#   Christopher Louly - 2026                                                        #
#                                                                                   #
#####################################################################################



# IMPORTS
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch import Tensor
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from typing import Literal, Sequence

from obj import RawData

# EXPORTS
__all__ = [
    "plot_view",
    "plot_coils",
    "plot_trajectory",
    "plot_image",
    "orthoview",
    "plot_mean_nav_image",
]



#####################################################################################
#   HELPER FUNCTIONS                                                                #
#####################################################################################
def _numpy(x: Tensor, *, magnitude: bool = False, phase: bool = False) -> np.ndarray:
    """
        Convert a tensor to a NumPy array for plotting. matplotlib.pyplot needs 
        numpy arrays, and this repository primarily works with torch tensors.
    """
    x = x.detach().cpu()

    if magnitude:
        x = x.abs()
    elif phase:
        x = x.angle()

    return x.numpy()

def _figure(ax: Axes | None = None, *, figsize: tuple[float, float] = (8, 5), projection: str | None = None, **kwargs) -> tuple[Figure, Axes]:
    """
        Create a figure and axes, or reuse an existing axes.
    """
    if ax is not None:
        return ax.figure, ax
    
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection=projection, **kwargs)

    return fig, ax

def _subplots(nrows: int, ncols: int = 1, *, figsize: tuple[float, float] | None = None, **kwargs) -> tuple[Figure, np.ndarray]:
    """
        Create a figure containing multiple axes.
    """
    if figsize is None:
        figsize = (8 * ncols, 4 * nrows)

    return plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        squeeze=False,
        **kwargs,
    )

def _image_axes(image: Tensor | np.ndarray, ax: Axes | None = None, *, component: Literal["magnitude", "real", "imag", "phase"] = "magnitude", figsize: tuple[float, float] = (6, 6), cmap: str = "gray", colorbar: bool = False, **kwargs) -> tuple[Figure, Axes]:
    """
        Display a 2D image with optional colorbar.
    """
    fig, ax = _figure(ax, figsize=figsize)
    image = _component(image, component)
    #image = _numpy(image)
    im = ax.imshow(image, cmap=cmap, **kwargs)

    if colorbar:
        fig.colorbar(im, ax=ax)

    return fig, ax

def _format_axes(ax: Axes, *, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None, grid: bool = False) -> None:
    """
        Apply common axes formatting.
    """
    if title is not None: ax.set_title(title)
    if xlabel is not None: ax.set_xlabel(xlabel)
    if ylabel is not None: ax.set_ylabel(ylabel)
    if grid: ax.grid(True, alpha=0.3)

def _signal(data: RawData, *, echo: int = 0, frame: int = 0, coil: int = 0, component: Literal["magnitude", "real", "imag", "phase"] = "magnitude") -> np.ndarray:
    """
        Extract a single raw-data signal.
    """
    x = data.data[:, echo, frame, coil].detach().cpu()
    return _component(x, component)

def _component(data: Tensor, component: Literal["magnitude", "real", "imag", "phase"] = "magnitude") -> np.ndarray:
    if isinstance(data, Tensor): data = data.numpy()
    if component == "magnitude": return np.abs(data)
    if component == "real": return data.real
    if component == "imag": return data.imag
    if component == "phase": return np.angle(data)
    raise ValueError(f"Unknown signal component: {component}")


#####################################################################################
#   PLOT SIGNAL                                                                     #
#####################################################################################
def plot_view(    
    data: RawData,
    *,
    echo: int = 0,
    frame: int = 0,
    coil: int = 0,
    component: Literal["magnitude", "real", "imag", "phase"] = "magnitude",
    ax: Axes | None = None,
    figsize: tuple[float, float] = (9, 4),
) -> tuple[Figure, Axes]:
    """
    Plot a single raw-data view.

    Parameters
    ----------
    data : RawData
        Raw MRI data.
    echo : int
        Echo index.
    frame : int
        Frame index.
    coil : int
        Coil index.
    component : str
        Signal component to display.
    ax : Axes, optional
        Existing axes to plot on.
    figsize : tuple
        Figure dimensions.

    Returns
    -------
    fig, ax
    """

    x = _signal(
        data,
        echo=echo,
        frame=frame,
        coil=coil,
        component=component,
    )

    fig, ax = _figure(ax, figsize=figsize)

    ax.plot(np.arange(x.size), x)

    _format_axes(
        ax,
        title=f"Raw Data | Echo {echo} | Frame {frame} | Coil {coil}",
        xlabel="Sample",
        ylabel=component.capitalize(),
        grid=True,
    )

    return fig, ax

def plot_coils(
    data: RawData,
    *,
    echo: int = 0,
    frame: int = 0,
    component: Literal["magnitude", "real", "imag", "phase"] = "magnitude",
    figsize: tuple[float, float] | None = None,
) -> tuple[Figure, np.ndarray]:
    """Plot the raw-data signal from every receive coil."""

    ncoils = data.data.shape[-1]

    fig, axes = _figure(
        figsize=figsize or (10, 8),
        sharex=True,
    )

    for coil in range(ncoils):
        x = _signal(
            data,
            echo=echo,
            frame=frame,
            coil=coil,
            component=component,
        )

        axes.plot(np.arange(x.size), x, label=f"Coil {coil}",)

    axes.set_xlabel("Sample")
    axes.legend()

    fig.suptitle(f"Raw Data | Echo {echo} | Frame {frame}")
    fig.tight_layout()

    return fig, axes




#####################################################################################
#   TRAJECTORIES                                                                    #
#####################################################################################
def plot_trajectory(
    data: RawData,
    *,
    echo: int = 0,
    frame: int = 0,
    dims: Sequence[int] = (0, 1),
    ax: Axes | None = None,
    figsize: tuple[float, float] = (7, 7),
    linewidth: float = 0.5,
    **kwargs,
) -> tuple[Figure, Axes]:
    """
    Plot a k-space trajectory.

    Parameters
    ----------
    data : RawData
        Raw MRI data.
    echo : int
        Echo index.
    frame : int
        Frame index.
    dims : Sequence[int]
        Trajectory dimensions to display (2D or 3D).
    ax : Axes, optional
        Existing axes to plot on.
    figsize : tuple
        Figure dimensions.
    linewidth : float
        Trajectory line width.

    Returns
    -------
    fig, ax
    """
    if len(dims) not in (2, 3):
        raise ValueError("Trajectory must have either 2 or 3 dimensions.")

    # Select the appropriate trajectory frame
    trajectory = data.traj[:, echo, 0 if data.traj.shape[2] == 1 else frame]

    trajectory = _numpy(trajectory)

    # Select trajectory dimensions
    trajectory = trajectory[:, dims]

    # Create axes
    if ax is None and len(dims) == 3:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig, ax = _figure(ax, figsize=figsize, projection="3d" if len(dims) == 3 else None,)

    # Plot trajectory
    if len(dims) == 2:
        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            linewidth=linewidth,
            **kwargs,
        )

        ax.set_aspect("equal")

        _format_axes(
            ax,
            xlabel="kx",
            ylabel="ky",
            title=f"Trajectory | Echo {echo} | Frame {frame}",
        )

    else:
        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            trajectory[:, 2],
            linewidth=linewidth,
            **kwargs,
        )

        ax.set_xlabel("kx")
        ax.set_ylabel("ky")
        ax.set_zlabel("kz")
        ax.set_title(f"Trajectory | Echo {echo} | Frame {frame}")

    return fig, ax



#####################################################################################
#   IMAGES                                                                          #
#####################################################################################
def plot_image(
    image: Tensor | np.ndarray,
    *,
    slice_index: int | None = None,
    axis: int = 2,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (6, 6),
    component: Literal["magnitude", "real", "imag", "phase"] = "magnitude",
    cmap: str = "gray",
    colorbar: bool = False,
    **kwargs,
) -> tuple[Figure, Axes]:
    """
    Display a 2D image or a slice of a 3D image.

    Complex images are displayed by magnitude.

    Parameters
    ----------
    image : Tensor or ndarray
        Image to display.
    slice_index : int, optional
        Slice index for 3D images. Required for 3D input.
    axis : int
        Axis along which to extract a slice.
    ax : Axes, optional
        Existing axes to plot on.
    figsize : tuple
        Figure dimensions.
    cmap : str
        Matplotlib colormap.
    colorbar : bool
        Whether to display a colorbar.

    Returns
    -------
    fig, ax
    """

    if isinstance(image, Tensor):
        image = _numpy(image, magnitude=True)
    else:
        image = np.abs(image)

    if image.ndim == 3:
        if slice_index is None:
            slice_index = image.shape[axis] // 2

        image = np.take(image, slice_index, axis=axis)

    if image.ndim != 2:
        raise ValueError(f"Expected a 2D or 3D image, got shape {image.shape}.")

    fig, ax = _image_axes(
        image,
        ax=ax,
        figsize=figsize,
        cmap=cmap,
        colorbar=colorbar,
        component=component,
        **kwargs,
    )

    _format_axes(
        ax,
        title="Image" if slice_index is None else f"Image | Slice {slice_index}",
    )

    ax.set_axis_off()

    return fig, ax

def orthoview(    
    image: Tensor | np.ndarray,
    *,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (6, 6),
    cmap: str = "gray",
    colorbar: bool = False,
    component: Literal["magnitude", "real", "imag", "phase"] = "magnitude",
    **kwargs,
) -> tuple[Figure, Axes]:
    if image.ndim == 2:
        return plot_image(
            image, 
            ax=ax, 
            figsize=figsize, 
            cmap=cmap, 
            colorbar=colorbar, 
            **kwargs
        )

    if image.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D image, got shape {image.shape}.")

    fig, ax = _subplots(1, 3, figsize=figsize)

    midpt = tuple([int(shp // 2) for shp in image.shape])

    plot_image(image[midpt[0], :, :], ax=ax[0], cmap=cmap, colorbar=colorbar, component=component, **kwargs)
    plot_image(image[:, midpt[1], :], ax=ax[1], cmap=cmap, colorbar=colorbar, component=component, **kwargs)
    plot_image(image[:, :, midpt[2]], ax=ax[2], cmap=cmap, colorbar=colorbar, component=component, **kwargs)

    return fig, ax

def plot_mean_nav_image(
    data: RawData,
    *,
    ax: Axes | None = None,
    zscore: bool = False,
    logscale: bool = False,
    figsize: tuple[float, float] = (6, 6),
    cmap: str = "gray",
    colorbar: bool = False,
    component: Literal["magnitude", "real", "imag", "phase"] = "magnitude",
    **kwargs,
) -> tuple[Figure, Axes]:
    navs = torch.mean(data.nav_data, dim=(0, -1)) # Take the complex navigator mean (over coil and sample dimension)

    if zscore:
        navs = (navs - torch.mean(navs, dim=1, keepdim=True)) / torch.std(navs, dim=1, keepdim=True)
    
    fig, ax = plot_image(
        navs.T,  
        figsize=figsize, 
        cmap=cmap, 
        colorbar=colorbar, 
        component=component,
        **kwargs
    )

    _format_axes(
        ax,
        title="Mean Navigator Signal",
        xlabel="View",
        ylabel="Frame"
    )

    return fig, ax