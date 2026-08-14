import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap


def plot_precipitation_data(data, title, bounds=None, base_cmap="RdYlGn_r", figsize=(10, 5), fontsize=10, do_save=False):
    """
    Plots precipitation data with a predefined colormap and intervals.
    
    Parameters:
        data (np.array): 2D numpy array of precipitation data.
        title (str): Title of the plot.
        bounds (list): List of precipitation intervals for the color boundaries. 
                       Default is [0, 0.1, 1, 5, 10, 25, 50, 100, 150, 250, 500].
        base_cmap (str): Name of the base colormap. Default is 'RdYlGn_r'.
        figsize (tuple): Size of the plot. Default is (10, 5).
    """
    # Convert to numpy if not already
    if not isinstance(data, np.ndarray):
        data = data.numpy()
    
    # Default precipitation intervals if not provided
    if bounds is None:
        bounds = [0, 0.1, 1, 5, 10, 25, 50, 100, 150, 250, 500]
    
    # Create a custom colormap with gray for the first interval
    base_colormap = plt.get_cmap(base_cmap)  # Use plt.get_cmap instead
    colors = ["gray"] + [base_colormap(i) for i in range(base_colormap.N)]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(boundaries=bounds, ncolors=len(colors), extend='max')

    # Plot the data
    fig, ax = plt.subplots(figsize=figsize)
    cax = ax.imshow(data, norm=norm, cmap=cmap)
    ax.set_title(title, fontsize=12)

    # Add a colorbar with matching intervals
    cbar = fig.colorbar(cax, ax=ax, orientation='vertical', extend='max', shrink=0.8)
    cbar.set_label("Precipitation (mm/day)", fontsize=10)
    cbar.set_ticks(bounds)
    cbar.set_ticklabels([f"{b}" for b in bounds])

    # Optional: Hide axis ticks for a cleaner global map view
    ax.set_xticks([])
    ax.set_yticks([])
    
    if do_save:
        plt.savefig(do_save, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_precipitation_data_with_coastlines(data, title, bounds=None, base_cmap="RdYlGn_r", figsize=(10, 5), fontsize=10, do_save=False):
    """
    Plots precipitation data using imshow with coastlines, ensuring consistency with non-Cartopy version.
    """
    # Convert to numpy if needed
    if not isinstance(data, np.ndarray):
        data = data.numpy()
    
    # Default precipitation intervals
    if bounds is None:
        bounds = [0, 0.1, 1, 5, 10, 25, 50, 100, 150, 250, 500]
    
    # Create colormap
    base_colormap = plt.get_cmap(base_cmap)
    colors = ["gray"] + [base_colormap(i / base_colormap.N) for i in range(base_colormap.N)]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(boundaries=bounds, ncolors=len(colors), extend='max')

    # Create latitude/longitude grids
    lat = np.linspace(-90, 90, data.shape[0])
    lon = np.linspace(-180, 180, data.shape[1])

    # Plot with Cartopy projection
    fig, ax = plt.subplots(figsize=figsize, subplot_kw={'projection': ccrs.PlateCarree(central_longitude=180)})
    ax.set_global()
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)

    cax = ax.imshow(data, norm=norm, cmap=cmap, extent=[-180, 180, -90, 90], origin='upper', aspect='1.0')

    ax.set_title(title, fontsize=fontsize)

    cbar = fig.colorbar(cax, ax=ax, orientation='vertical', extend='max', shrink=0.8)
    cbar.set_label("Precipitation (mm/day)", fontsize=fontsize)
    cbar.set_ticks(bounds)


def plot_precipitation_data_climatology(ax, data, title, bounds, base_cmap="RdYlGn_r"):
    """
    Plots precipitation data on a given axis with a predefined colormap and intervals.
    
    Parameters:
        ax (matplotlib.axes.Axes): Axis to plot on.
        data (np.array): 2D numpy array of precipitation data.
        title (str): Title of the plot.
        bounds (list): List of precipitation intervals for the color boundaries.
        base_cmap (str): Name of the base colormap. Default is 'RdYlGn_r'.
    """
    if not isinstance(data, np.ndarray):
        data = data.numpy()
    
    # Create a colormap
    base_colormap = plt.get_cmap(base_cmap)
    colors = ["gray"] + [base_colormap(i) for i in range(base_colormap.N)]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(boundaries=bounds, ncolors=len(colors), extend='max')

    cax = ax.imshow(data, norm=norm, cmap=cmap, aspect='equal')  # Keep the 2:1 ratio
    ax.set_title(title, fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    
    return cax, norm, cmap


def histograms_three_np(original, generated, label, log=True, xlim_end=None, var="p",alpha_1=1,density=True,
                        alpha_2=1, alpha_3=1,bins=100,label_name=['Original', 'Generated', 'Unet'],title=None
                       , y_ax_name="Frequency", x_ax_name="Precipitation  [mm/d]", do_savefig=None):
    _, ax = plt.subplots()

    original = original.flatten()
    generated = generated.flatten()
    label = label.flatten()

    _ = plt.hist(original,
                bins=bins,
                histtype='step',
                log=log,
                density=density,
                alpha=alpha_1,
                linewidth=2,
                label=label_name[0])


    _ = plt.hist(generated,
                bins=bins,
                histtype='step',
                log=log,
                density=density,
                alpha=alpha_2,
                linewidth=2,
                label=label_name[1])
    
    
    _ = plt.hist(label,
                bins=bins,
                histtype='step',
                log=log,
                density=density,
                alpha=alpha_3,
                linewidth=2,
                label=label_name[2])
    
    
    plt.xlabel(x_ax_name)
    plt.ylabel(y_ax_name)
    if xlim_end:
        plt.xlim(0, xlim_end)
    
    if title:
        plt.title(title)
    plt.grid()
    plt.legend()
    
    if do_savefig:  
        plt.savefig(do_savefig)  
        print("saving to",do_savefig)
    plt.show()


def histograms_three(original, generated, label, log=True, xlim_end=None, var="p", 
                     label_name=['Original', 'Generated', 'Unet'], do_savefig=None, bins=300):
    fig, ax = plt.subplots(figsize=(10, 6))  # Set a larger figure size for visibility

    original = original.cpu().flatten()
    generated = generated.cpu().flatten()
    label = label.cpu().flatten()

    # Plot each histogram with a label for the legend
    ax.hist(original, bins=bins, histtype='step', log=log, density=True,
            linewidth=2, label=label_name[0])
    ax.hist(generated, bins=bins, histtype='step', log=log, density=True,
            linewidth=2, label=label_name[1])
    ax.hist(label, bins=bins, histtype='step', log=log, density=True,
            linewidth=2, label=label_name[2])

    # Set axis labels
    ax.set_xlabel('Temperature [K]' if var == "t" else 'Precipitation [mm/d]')
    ax.set_ylabel('Histogram')
    
    # Set x-axis limit if specified
    if xlim_end:
        ax.set_xlim(0, xlim_end)

    # Display the legend
    ax.legend(loc='best')

    # Save the figure if specified
    if do_savefig:  
        fig.savefig(do_savefig, bbox_inches="tight")  # Ensures the legend is included in saved image
        print("saving to", do_savefig)
    
    plt.show()


def latitudinal_mean_three(original, generated, label, var="p", label_name=['Original', 'Generated', 'Unet'], do_savefig=False): 
    original = original.cpu().mean(dim=(0, 1, 2))
    generated = generated.cpu().mean(dim=(0, 1, 2))
    label = label.cpu().mean(dim=(0, 1, 2))
    
    latitudes = range(original.shape[0])  
    
    fig, ax = plt.subplots()
    ax.plot(latitudes, original, label=label_name[0])
    ax.plot(latitudes, generated, label=label_name[1])
    ax.plot(latitudes, label, label=label_name[2])
    ax.set_xlabel('Longitude')
    if var=="t":
        ax.set_ylabel('Temperature')
    else:
        ax.set_ylabel('Precipitation')
    ax.legend()
    if do_savefig:  
        plt.savefig(do_savefig)  
        print("saving to", do_savefig)
    plt.show()


def longitudinal_mean_three(original, generated, label, var="p", label_name=['Original', 'Generated', 'Unet'], do_savefig=None): 
    original = original.cpu().mean(dim=(0, 1, 3))
    generated = generated.cpu().mean(dim=(0, 1, 3))
    label = label.cpu().mean(dim=(0, 1, 3))
    
    latitudes = range(original.shape[0])  
    
    fig, ax = plt.subplots()
    ax.plot(latitudes, original, label=label_name[0])
    ax.plot(latitudes, generated, label=label_name[1])
    ax.plot(latitudes, label, label=label_name[2])
    ax.set_xlabel('Latitude')
    if var=="t":
        ax.set_ylabel('Temperature')
    else:
        ax.set_ylabel('Precipitation')
    ax.legend()
    
    if do_savefig:  
        plt.savefig(do_savefig)  
        print("saving to", do_savefig)
    plt.show()


def latitudinal_profile_three_global(original, generated, label, ax=None,
                             label_name=['Original', 'Generated', 'Comparison'],
                             y_ax_name="Mean precipitation [mm/d]", x_ax_name='Longitude',
                             title_name="Latitudinal mean plot",do_savefig=False, legend=False):
    
    original = np.mean(original, axis=(0, 1, 2))
    generated = np.mean(generated, axis=(0, 1, 2))
    label = np.mean(label, axis=(0, 1, 2))
    
    latitudes = np.arange(-180, 180, 0.25)
    
    if ax==None:
        fig, ax = plt.subplots()
    ax.plot(latitudes, original, label=label_name[0], color='#FFA500')   # era5 lr       # orange  
    ax.plot(latitudes, generated, label=label_name[1], color='#000000')  # era5 hr       # black
    ax.plot(latitudes, label, label=label_name[2], color='#FF00FF')      # DM            # magenta
    ax.set_xlabel(x_ax_name)
    ax.set_ylabel(y_ax_name)
    if legend==True:
        ax.legend()
    ax.set_title(title_name)
    
    if do_savefig:  
        plt.savefig(do_savefig)  
        print("saving to",do_savefig)
