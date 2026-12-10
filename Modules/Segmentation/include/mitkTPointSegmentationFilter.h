/*============================================================================

The Medical Imaging Interaction Toolkit (MITK)

Copyright (c) German Cancer Research Center (DKFZ)
All rights reserved.

Use of this source code is governed by a 3-clause BSD license that can be
found in the LICENSE file.

============================================================================*/

#ifndef mitkTPointSegmentationFilter_h
#define mitkTPointSegmentationFilter_h

#include <mitkImageToImageFilter.h>

#include <MitkSegmentationExports.h>

#include <optional>
#include <vector>

namespace mitk
{
  /**
    \brief Creates a binary mask of the bright pixels of an image, using a threshold found by the T-point method.

    The T-point method (Coudray, Buessler and Urban, "Robust threshold estimation for
    images with unimodal histograms", Pattern Recognition Letters 31(9), 2010) targets
    histograms with one dominant peak, where Otsu's criterion tends to fail. The histogram
    tail from the peak to the bright end is approximated by two line segments; the split
    with the smallest summed fit error of both segments wins, and the threshold is the
    center of the first bin after the split. This follows the tpoint() function of the R
    package PlaquePicker (Enzlein et al., 2020), so that masks agree with analyses done there.
    One known difference: PlaquePicker bins with R's hist(), which rounds the bin edges to
    "pretty" values; this filter uses equal-width bins between the smallest and largest value.

    Only finite, non-zero pixels inside the optional region mask contribute to the histogram,
    because zero marks pixels without signal (e.g. off-tissue) in mass spectrometry images.

    Output label values:
    - 1: pixels inside the region with an intensity strictly above the threshold, then dilated
      in-plane by DilationRadius pixels (diamond-shaped neighborhood), clipped to the region.
    - 2: (only if CreateBackground is on) the remaining finite pixels inside the region.
    - 0: everything else.

    If the best fit is a single line over the whole tail, there is no threshold; as in
    PlaquePicker, the threshold is then set to the maximum intensity and the mask is empty.

    For integer pixel types the number of bins is capped at the number of distinct
    intensities in the input range, so that each bin covers whole intensity steps.

    \sa OtsuSegmentationFilter, TPointTool3D
  */
  class MITKSEGMENTATION_EXPORT TPointSegmentationFilter : public ImageToImageFilter
  {
  public:
    mitkClassMacro(TPointSegmentationFilter, ImageToImageFilter);
    itkFactorylessNewMacro(Self);

    /** \brief Error measure of a line fit to the histogram counts h over the bin positions g of a segment. */
    enum class FitError
    {
      /** Shh - Sh/n - (n Sgh - Sg Sh)^2 / (n (n Sgg - Sg^2)), as implemented in PlaquePicker::tpoint. */
      PlaquePicker,
      /** Shh - Sh^2/n - (n Sgh - Sg Sh)^2 / (n (n Sgg - Sg^2)), the residual sum of squares of a least-squares fit. */
      LeastSquares
    };

    /** \brief Number of equal-width histogram bins spanning the histogram values' range. Must be at least 4. */
    itkSetMacro(NumberOfBins, unsigned int);
    itkGetConstMacro(NumberOfBins, unsigned int);

    itkSetEnumMacro(FitErrorMeasure, FitError);
    itkGetEnumMacro(FitErrorMeasure, FitError);

    /** \brief Number of in-plane dilation steps applied to the mask, each by one pixel along x and y. */
    itkSetMacro(DilationRadius, unsigned int);
    itkGetConstMacro(DilationRadius, unsigned int);

    /** \brief Whether the remaining region pixels are labeled 2. */
    itkSetMacro(CreateBackground, bool);
    itkGetConstMacro(CreateBackground, bool);
    itkBooleanMacro(CreateBackground);

    /**
     * \brief Restricts histogram and output to the non-zero pixels of a mask.
     *
     * The mask must have the pixel type of mitk::Label and the same number of pixels as the
     * input, in the same order. Pass nullptr to use the whole image.
     */
    void SetRegionMask(const Image* mask);

    /** \brief Threshold in input intensity units; valid after Update(). */
    itkGetConstMacro(Threshold, double);

    /** \brief False if no split of the histogram tail was found; the mask is empty then. Valid after Update(). */
    itkGetConstMacro(ThresholdFound, bool);

    /** \brief Number of pixels labeled 1; valid after Update(). */
    itkGetConstMacro(NumberOfMaskPixels, std::size_t);

    /** \brief Number of finite pixels inside the region; valid after Update(). */
    itkGetConstMacro(NumberOfRegionPixels, std::size_t);

    /**
     * \brief Computes the T-point threshold bin of a histogram.
     *
     * \return Index of the first bin after the best split, or nothing if a single line over
     *         the whole tail fits best.
     * \throws mitk::Exception if the histogram is empty or the tail from the peak to the last
     *         bin has fewer than two bins.
     */
    static std::optional<std::size_t> ComputeThresholdBin(const std::vector<double>& histogram, FitError fitError);

  protected:
    TPointSegmentationFilter() = default;
    ~TPointSegmentationFilter() override = default;

    void GenerateData() override;

  private:
    template <typename TPixel, unsigned int VImageDimension>
    void Apply(const itk::Image<TPixel, VImageDimension>* input);

    unsigned int m_NumberOfBins = 500;
    FitError m_FitErrorMeasure = FitError::PlaquePicker;
    unsigned int m_DilationRadius = 0;
    bool m_CreateBackground = false;
    Image::ConstPointer m_RegionMask;

    double m_Threshold = 0.0;
    bool m_ThresholdFound = false;
    std::size_t m_NumberOfMaskPixels = 0;
    std::size_t m_NumberOfRegionPixels = 0;
  };
}

#endif
