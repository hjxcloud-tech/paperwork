"""
Visualization module for financial risk management project.
Provides consistent, professional chart styling for all outputs.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import pandas as pd
import numpy as np
import logging
from config import (COLOR_PRIMARY, COLOR_SECONDARY, COLOR_TERTIARY,
                   FIG_SIZE, DPI, FONT_TITLE, FONT_AXIS, FONT_TICKS,
                   PLOT_STYLE, FIGURES_DIR, KPMG_BLUE, KPMG_GREEN, KPMG_GRAY,
                   LINE_WIDTH, GRID_ALPHA, LEGEND_FONT_SIZE)

logger = logging.getLogger(__name__)

def set_plot_style():
    """
    Set consistent plot style for all charts.
    """
    try:
        # Set seaborn style
        sns.set_style("whitegrid")

        # Set matplotlib rcParams for consistent styling
        plt.rcParams.update({
            # Figure settings
            'figure.figsize': FIG_SIZE,
            'figure.dpi': DPI,
            'savefig.dpi': DPI,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1,

            # Font settings
            'font.size': FONT_TICKS,
            'axes.titlesize': FONT_TITLE,
            'axes.labelsize': FONT_AXIS,
            'xtick.labelsize': FONT_TICKS,
            'ytick.labelsize': FONT_TICKS,
            'legend.fontsize': LEGEND_FONT_SIZE,
            'figure.titlesize': FONT_TITLE + 2,

            # Line settings - KPMG professional styling
            'lines.linewidth': LINE_WIDTH,
            'lines.markersize': 6,
            'lines.markeredgewidth': 1,

            # Grid settings - KPMG professional styling
            'grid.alpha': GRID_ALPHA,
            'grid.linestyle': '--',
            'grid.linewidth': 0.5,

            # Legend settings
            'legend.frameon': True,
            'legend.framealpha': 0.9,
            'legend.edgecolor': 'black',
            'legend.fancybox': False,

            # Axes settings
            'axes.edgecolor': 'black',
            'axes.linewidth': 1,
            'axes.titlepad': 20,
            'axes.labelpad': 10,

            # Color cycle - KPMG professional palette
            'axes.prop_cycle': mpl.cycler(color=[KPMG_BLUE, KPMG_GREEN, KPMG_GRAY,
                                                 COLOR_SECONDARY, COLOR_TERTIARY]),
        })

        logger.info("Plot style set successfully")

    except Exception as e:
        logger.error(f"Error setting plot style: {str(e)}")
        raise

def create_figure(title=None, figsize=None, dpi=None):
    """
    Create a new figure with consistent styling.

    Args:
        title (str, optional): Figure title
        figsize (tuple, optional): Figure size (width, height) in inches
        dpi (int, optional): Figure DPI

    Returns:
        tuple: (fig, ax) matplotlib figure and axes
    """
    try:
        if figsize is None:
            figsize = FIG_SIZE
        if dpi is None:
            dpi = DPI

        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

        if title:
            ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold',
                        color=KPMG_BLUE, pad=20)

        # Apply consistent grid - KPMG professional styling
        ax.grid(True, alpha=GRID_ALPHA)

        return fig, ax

    except Exception as e:
        logger.error(f"Error creating figure: {str(e)}")
        raise

def apply_consulting_style(ax, title=None, xlabel=None, ylabel=None):
    """
    Apply consulting company style to axes.

    Args:
        ax (matplotlib.axes.Axes): Axes to style
        title (str, optional): Axes title
        xlabel (str, optional): X-axis label
        ylabel (str, optional): Y-axis label
    """
    try:
        if title:
            ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold',
                        color=KPMG_BLUE, pad=20)

        if xlabel:
            ax.set_xlabel(xlabel, fontsize=FONT_AXIS)

        if ylabel:
            ax.set_ylabel(ylabel, fontsize=FONT_AXIS)

        # Set tick parameters
        ax.tick_params(axis='both', which='major', labelsize=FONT_TICKS)

        # Add light grid - KPMG professional styling
        ax.grid(True, alpha=GRID_ALPHA, linestyle='--', linewidth=0.5)

        # Remove spines (optional consulting style)
        # ax.spines['top'].set_visible(False)
        # ax.spines['right'].set_visible(False)

    except Exception as e:
        logger.error(f"Error applying consulting style: {str(e)}")
        raise

def add_data_source(ax, source_text="Data: S&P 500, US Treasury, Bloomberg",
                   position='bottom_right', fontsize=8):
    """
    Add data source annotation to chart.

    Args:
        ax (matplotlib.axes.Axes): Axes to add annotation to
        source_text (str): Source text
        position (str): 'bottom_right', 'bottom_left', 'top_right', 'top_left'
        fontsize (int): Font size for annotation
    """
    try:
        # Define positions
        positions = {
            'bottom_right': (0.98, 0.02),
            'bottom_left': (0.02, 0.02),
            'top_right': (0.98, 0.98),
            'top_left': (0.02, 0.98)
        }

        if position not in positions:
            position = 'bottom_right'

        x, y = positions[position]
        ha = 'right' if 'right' in position else 'left'
        va = 'top' if 'top' in position else 'bottom'

        ax.annotate(source_text,
                   xy=(x, y), xycoords='axes fraction',
                   ha=ha, va=va,
                   fontsize=fontsize, alpha=0.7,
                   bbox=dict(boxstyle='round,pad=0.3',
                            facecolor='white', alpha=0.8,
                            edgecolor='gray', linewidth=0.5))

    except Exception as e:
        logger.error(f"Error adding data source: {str(e)}")
        raise

def add_watermark(fig, text="CONFIDENTIAL", alpha=0.05, fontsize=60):
    """
    Add watermark to figure.

    Args:
        fig (matplotlib.figure.Figure): Figure to add watermark to
        text (str): Watermark text
        alpha (float): Transparency level
        fontsize (int): Font size for watermark
    """
    try:
        fig.text(0.5, 0.5, text, fontsize=fontsize,
                color='gray', alpha=alpha,
                ha='center', va='center',
                rotation=30, fontweight='bold',
                transform=fig.transFigure)

    except Exception as e:
        logger.error(f"Error adding watermark: {str(e)}")
        raise

def save_figure(fig, filename, dpi=None, bbox_inches='tight'):
    """
    Save figure with consistent settings.

    Args:
        fig (matplotlib.figure.Figure): Figure to save
        filename (str): Filename (without path)
        dpi (int, optional): DPI for saving
        bbox_inches (str): Bbox inches setting

    Returns:
        str: Full path to saved file
    """
    try:
        if dpi is None:
            dpi = DPI

        # Ensure filename has .png extension
        if not filename.endswith('.png'):
            filename += '.png'

        # Create full path
        filepath = f"{FIGURES_DIR}/{filename}"

        # Save figure
        fig.savefig(filepath, dpi=dpi, bbox_inches=bbox_inches)
        logger.info(f"Figure saved to {filepath}")

        return filepath

    except Exception as e:
        logger.error(f"Error saving figure: {str(e)}")
        raise

def create_correlation_heatmap(corr_matrix, title="Correlation Matrix", save=True):
    """
    Create professional correlation heatmap.

    Args:
        corr_matrix (pd.DataFrame): Correlation matrix
        title (str): Chart title
        save (bool): Whether to save the figure

    Returns:
        tuple: (fig, ax) matplotlib figure and axes
    """
    try:
        fig, ax = plt.subplots(figsize=FIG_SIZE)

        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        # Create heatmap
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".3f",
                   cmap="coolwarm", center=0, square=True,
                   cbar_kws={"shrink": 0.8}, ax=ax)

        # Apply consulting style
        apply_consulting_style(ax, title=title)

        # Adjust layout
        plt.tight_layout()

        if save:
            save_figure(fig, "correlation_matrix")

        return fig, ax

    except Exception as e:
        logger.error(f"Error creating correlation heatmap: {str(e)}")
        raise

def create_time_series_plot(data, title="Time Series Analysis", ylabel="Value",
                           legend_labels=None, save=True, filename=None):
    """
    Create professional time series plot.

    Args:
        data (pd.DataFrame or pd.Series): Time series data
        title (str): Chart title
        ylabel (str): Y-axis label
        legend_labels (list): Legend labels
        save (bool): Whether to save the figure
        filename (str): Custom filename

    Returns:
        tuple: (fig, ax) matplotlib figure and axes
    """
    try:
        fig, ax = create_figure(title=title)

        if isinstance(data, pd.Series):
            # Single series - KPMG professional styling
            ax.plot(data.index, data.values, color=KPMG_BLUE, linewidth=LINE_WIDTH)
            if legend_labels:
                ax.legend([legend_labels[0]] if isinstance(legend_labels, list) else [legend_labels])
        else:
            # Multiple series - KPMG professional color palette
            colors = [KPMG_BLUE, KPMG_GREEN, KPMG_GRAY, COLOR_SECONDARY, COLOR_TERTIARY]
            for i, column in enumerate(data.columns):
                color = colors[i % len(colors)]
                ax.plot(data.index, data[column].values,
                       color=color, linewidth=LINE_WIDTH,
                       label=column if legend_labels is None else legend_labels[i])

            # Add legend
            ax.legend(loc='best', frameon=True)

        # Apply consulting style
        apply_consulting_style(ax, xlabel="Date", ylabel=ylabel)

        # Format x-axis dates
        plt.xticks(rotation=45)

        # Add data source
        add_data_source(ax)

        # Adjust layout
        plt.tight_layout()

        if save:
            if filename is None:
                filename = title.lower().replace(" ", "_")
            save_figure(fig, filename)

        return fig, ax

    except Exception as e:
        logger.error(f"Error creating time series plot: {str(e)}")
        raise

def create_histogram(data, title="Distribution Analysis", xlabel="Value",
                    bins=50, density=True, save=True, filename=None):
    """
    Create professional histogram.

    Args:
        data (pd.Series or np.array): Data for histogram
        title (str): Chart title
        xlabel (str): X-axis label
        bins (int): Number of bins
        density (bool): Whether to show density
        save (bool): Whether to save the figure
        filename (str): Custom filename

    Returns:
        tuple: (fig, ax) matplotlib figure and axes
    """
    try:
        fig, ax = create_figure(title=title)

        # Create histogram - KPMG professional styling
        ax.hist(data, bins=bins, color=KPMG_BLUE,
               alpha=0.7, edgecolor='black', linewidth=0.5,
               density=density)

        # Add vertical line for mean
        mean_value = np.mean(data)
        ax.axvline(x=mean_value, color='red', linestyle='-', linewidth=2,
                  label=f'Mean: {mean_value:.4f}')

        # Add vertical line for median
        median_value = np.median(data)
        ax.axvline(x=median_value, color='green', linestyle='--', linewidth=2,
                  label=f'Median: {median_value:.4f}')

        # Apply consulting style
        apply_consulting_style(ax, xlabel=xlabel,
                             ylabel='Density' if density else 'Frequency')

        # Add legend
        ax.legend(loc='best', frameon=True)

        # Add data source
        add_data_source(ax)

        # Adjust layout
        plt.tight_layout()

        if save:
            if filename is None:
                filename = title.lower().replace(" ", "_")
            save_figure(fig, filename)

        return fig, ax

    except Exception as e:
        logger.error(f"Error creating histogram: {str(e)}")
        raise

def create_bar_chart(categories, values, title="Bar Chart Analysis",
                    xlabel="Category", ylabel="Value", save=True, filename=None):
    """
    Create professional bar chart.

    Args:
        categories (list): Category labels
        values (list): Bar values
        title (str): Chart title
        xlabel (str): X-axis label
        ylabel (str): Y-axis label
        save (bool): Whether to save the figure
        filename (str): Custom filename

    Returns:
        tuple: (fig, ax) matplotlib figure and axes
    """
    try:
        fig, ax = create_figure(title=title)

        # Create bar chart - KPMG professional styling
        x = np.arange(len(categories))
        bars = ax.bar(x, values, color=KPMG_BLUE, alpha=0.8,
                     edgecolor='black', linewidth=1)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + max(values)*0.01,
                   f'{value:.3f}', ha='center', va='bottom',
                   fontsize=FONT_TICKS - 2)

        # Apply consulting style
        apply_consulting_style(ax, xlabel=xlabel, ylabel=ylabel)

        # Set x-axis ticks
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=45, ha='right')

        # Add data source
        add_data_source(ax)

        # Adjust layout
        plt.tight_layout()

        if save:
            if filename is None:
                filename = title.lower().replace(" ", "_")
            save_figure(fig, filename)

        return fig, ax

    except Exception as e:
        logger.error(f"Error creating bar chart: {str(e)}")
        raise

def create_scatter_plot(x_data, y_data, title="Scatter Plot Analysis",
                       xlabel="X Variable", ylabel="Y Variable",
                       regression_line=False, save=True, filename=None):
    """
    Create professional scatter plot.

    Args:
        x_data (pd.Series or np.array): X-axis data
        y_data (pd.Series or np.array): Y-axis data
        title (str): Chart title
        xlabel (str): X-axis label
        ylabel (str): Y-axis label
        regression_line (bool): Whether to add regression line
        save (bool): Whether to save the figure
        filename (str): Custom filename

    Returns:
        tuple: (fig, ax) matplotlib figure and axes
    """
    try:
        fig, ax = create_figure(title=title)

        # Create scatter plot - KPMG professional styling
        ax.scatter(x_data, y_data, color=KPMG_BLUE, alpha=0.6,
                  edgecolor='black', linewidth=0.5, s=30)

        # Add regression line if requested
        if regression_line:
            z = np.polyfit(x_data, y_data, 1)
            p = np.poly1d(z)
            ax.plot(x_data, p(x_data), color=KPMG_GREEN, linewidth=LINE_WIDTH,
                   label=f'y = {z[0]:.4f}x + {z[1]:.4f}')
            ax.legend(loc='best', frameon=True)

        # Apply consulting style
        apply_consulting_style(ax, xlabel=xlabel, ylabel=ylabel)

        # Add correlation coefficient annotation
        correlation = np.corrcoef(x_data, y_data)[0, 1]
        ax.annotate(f'Correlation: {correlation:.3f}',
                   xy=(0.02, 0.98), xycoords='axes fraction',
                   ha='left', va='top',
                   fontsize=FONT_TICKS,
                   bbox=dict(boxstyle='round,pad=0.3',
                            facecolor='white', alpha=0.8))

        # Add data source
        add_data_source(ax)

        # Adjust layout
        plt.tight_layout()

        if save:
            if filename is None:
                filename = title.lower().replace(" ", "_")
            save_figure(fig, filename)

        return fig, ax

    except Exception as e:
        logger.error(f"Error creating scatter plot: {str(e)}")
        raise

def create_dashboard_layout(nrows, ncols, figsize=None, dpi=None):
    """
    Create dashboard layout with multiple subplots.

    Args:
        nrows (int): Number of rows
        ncols (int): Number of columns
        figsize (tuple, optional): Figure size
        dpi (int, optional): Figure DPI

    Returns:
        tuple: (fig, axes) matplotlib figure and axes array
    """
    try:
        if figsize is None:
            # Adjust figsize based on number of subplots
            base_width, base_height = FIG_SIZE
            figsize = (base_width * ncols, base_height * nrows)

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=dpi)

        # Flatten axes array if needed
        if nrows == 1 and ncols == 1:
            axes = np.array([axes])
        elif nrows == 1 or ncols == 1:
            axes = axes.flatten()

        # Apply consistent style to all axes
        if isinstance(axes, np.ndarray):
            for ax in axes.flatten():
                ax.grid(True, alpha=0.3)
                ax.tick_params(axis='both', which='major', labelsize=FONT_TICKS)

        return fig, axes

    except Exception as e:
        logger.error(f"Error creating dashboard layout: {str(e)}")
        raise

def export_all_figures_to_pdf(figures, filename="risk_analysis_report.pdf"):
    """
    Export multiple figures to a single PDF file.

    Args:
        figures (list): List of matplotlib figures
        filename (str): Output PDF filename

    Returns:
        str: Path to saved PDF
    """
    try:
        from matplotlib.backends.backend_pdf import PdfPages

        filepath = f"{FIGURES_DIR}/{filename}"

        with PdfPages(filepath) as pdf:
            for fig in figures:
                pdf.savefig(fig, bbox_inches='tight')

        logger.info(f"All figures exported to PDF: {filepath}")
        return filepath

    except ImportError:
        logger.warning("PDF export requires matplotlib PDF backend")
        return None
    except Exception as e:
        logger.error(f"Error exporting figures to PDF: {str(e)}")
        raise

def create_summary_table(data, title="Summary Table", save=True, filename=None):
    """
    Create professional summary table visualization.

    Args:
        data (pd.DataFrame): Data for table
        title (str): Table title
        save (bool): Whether to save as image
        filename (str): Custom filename

    Returns:
        matplotlib.figure.Figure: Figure with table
    """
    try:
        fig, ax = plt.subplots(figsize=FIG_SIZE)
        ax.axis('tight')
        ax.axis('off')

        # Create table
        table = ax.table(cellText=data.values,
                        colLabels=data.columns,
                        rowLabels=data.index if hasattr(data, 'index') else None,
                        cellLoc='center',
                        loc='center')

        # Style table
        table.auto_set_font_size(False)
        table.set_fontsize(FONT_TICKS - 2)
        table.scale(1, 1.5)

        # Color header row - KPMG professional styling
        for j in range(len(data.columns)):
            table[(0, j)].set_facecolor(KPMG_BLUE)
            table[(0, j)].set_text_props(weight='bold', color='white')

        # Add title - KPMG professional styling
        ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold',
                    color=KPMG_BLUE, pad=20)

        # Adjust layout
        plt.tight_layout()

        if save:
            if filename is None:
                filename = title.lower().replace(" ", "_")
            save_figure(fig, filename)

        return fig

    except Exception as e:
        logger.error(f"Error creating summary table: {str(e)}")
        raise

def add_event_annotations(ax, data_series, events_dict=None, short_names_dict=None,
                         y_position='top', fontsize=None, color=None, linewidth=None):
    """
    Add consistent event annotations to time series charts with intelligent positioning.

    Args:
        ax (matplotlib.axes.Axes): Axes to add annotations to
        data_series (pd.Series): Time series data for calculating y-range
        events_dict (dict, optional): Dictionary of event_name: date_string.
            Defaults to config.MAJOR_EVENTS
        short_names_dict (dict, optional): Dictionary of event_name: short_name.
            Defaults to config.EVENT_SHORT_NAMES
        y_position (str): 'top', 'bottom', or 'alternate' for label placement
        fontsize (int, optional): Font size for labels. Defaults to config.EVENT_TEXT_SIZE
        color (str, optional): Line color. Defaults to config.EVENT_LINE_COLOR
        linewidth (float, optional): Line width. Defaults to config.EVENT_LINE_WIDTH

    Returns:
        list: List of event names that were successfully annotated
    """
    try:
        from config import (MAJOR_EVENTS, EVENT_SHORT_NAMES, EVENT_LINE_COLOR,
                          EVENT_LINE_WIDTH, EVENT_LINE_ALPHA, EVENT_TEXT_COLOR,
                          EVENT_TEXT_SIZE, EVENT_BOX_ALPHA, KPMG_GRAY)

        # Use defaults if not provided
        if events_dict is None:
            events_dict = MAJOR_EVENTS
        if short_names_dict is None:
            short_names_dict = EVENT_SHORT_NAMES
        if fontsize is None:
            fontsize = EVENT_TEXT_SIZE
        if color is None:
            color = EVENT_LINE_COLOR
        if linewidth is None:
            linewidth = EVENT_LINE_WIDTH

        logger.info(f"Adding event annotations for {len(events_dict)} events")

        # Get y-range for positioning
        y_min, y_max = ax.get_ylim()
        y_range = y_max - y_min

        # Calculate positions for labels
        if y_position == 'top':
            vertical_base = y_max - 0.05 * y_range
            vertical_direction = -1
        elif y_position == 'bottom':
            vertical_base = y_min + 0.05 * y_range
            vertical_direction = 1
        else:  # 'alternate'
            # Alternate between top and bottom
            vertical_base_top = y_max - 0.05 * y_range
            vertical_base_bottom = y_min + 0.05 * y_range

        event_labels_added = []

        for i, (event_name, event_date_str) in enumerate(events_dict.items()):
            event_date = pd.to_datetime(event_date_str)

            # Check if event is within data range
            if event_date < data_series.index[0] or event_date > data_series.index[-1]:
                continue

            # Add vertical line with enhanced visibility
            ax.axvline(x=event_date, color=color, linestyle='--',
                      linewidth=linewidth, alpha=EVENT_LINE_ALPHA)

            # Get short name (use mapping or first word as fallback)
            if event_name in short_names_dict:
                short_name = short_names_dict[event_name]
            else:
                # Fallback: use first word, but this should rarely happen
                short_name = event_name.split()[0]
                logger.warning(f"No short name mapping for {event_name}, using '{short_name}'")

            # Calculate vertical position for label
            if y_position == 'alternate':
                # Alternate between top and bottom to avoid overlap
                if i % 2 == 0:
                    vertical_position = vertical_base_top - (i//2) * 0.12 * y_range
                else:
                    vertical_position = vertical_base_bottom + (i//2) * 0.12 * y_range
            elif y_position == 'top':
                vertical_position = vertical_base + vertical_direction * (i % 4) * 0.1 * y_range
            elif y_position == 'bottom':
                vertical_position = vertical_base + vertical_direction * (i % 4) * 0.1 * y_range

            # Add text label with enhanced visibility
            ax.text(event_date, vertical_position, short_name,
                   fontsize=fontsize, color=EVENT_TEXT_COLOR, ha='center', va='bottom',
                   rotation=90, alpha=EVENT_BOX_ALPHA, backgroundcolor='white',
                   bbox=dict(boxstyle="round,pad=0.2", facecolor='white',
                            edgecolor=EVENT_TEXT_COLOR, linewidth=1, alpha=EVENT_BOX_ALPHA))

            event_labels_added.append(event_name)

        # Reset y-limits in case text labels expanded them
        ax.set_ylim(y_min, y_max)

        logger.info(f"Added {len(event_labels_added)} event annotations")
        return event_labels_added

    except Exception as e:
        logger.error(f"Error adding event annotations: {str(e)}")
        raise

if __name__ == "__main__":
    # Test the visualization module
    import logging
    logging.basicConfig(level=logging.INFO)

    print("Testing visualization module...")

    # Set plot style
    set_plot_style()

    # Create sample data
    dates = pd.date_range('2023-01-01', periods=100, freq='B')
    sample_data = pd.DataFrame({
        'Series1': np.random.randn(100).cumsum(),
        'Series2': np.random.randn(100).cumsum() * 0.5
    }, index=dates)

    # Test correlation heatmap
    corr_matrix = sample_data.corr()
    create_correlation_heatmap(corr_matrix, title="Sample Correlation Matrix")

    # Test time series plot
    create_time_series_plot(sample_data, title="Sample Time Series",
                           ylabel="Value", legend_labels=['Series 1', 'Series 2'])

    # Test histogram
    create_histogram(sample_data['Series1'], title="Sample Distribution",
                    xlabel="Series 1 Value")

    # Test bar chart
    categories = ['A', 'B', 'C', 'D']
    values = [1.2, 2.3, 3.4, 4.5]
    create_bar_chart(categories, values, title="Sample Bar Chart",
                    xlabel="Category", ylabel="Value")

    # Test scatter plot
    create_scatter_plot(sample_data['Series1'], sample_data['Series2'],
                       title="Sample Scatter Plot", xlabel="Series 1",
                       ylabel="Series 2", regression_line=True)

    print("Visualization module tests completed successfully")