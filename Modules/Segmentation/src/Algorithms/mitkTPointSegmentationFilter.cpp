/*============================================================================

The Medical Imaging Interaction Toolkit (MITK)

Copyright (c) German Cancer Research Center (DKFZ)
All rights reserved.

Use of this source code is governed by a 3-clause BSD license that can be
found in the LICENSE file.

============================================================================*/

#include <mitkTPointSegmentationFilter.h>

#include <mitkImageAccessByItk.h>
#include <mitkImageCast.h>
#include <mitkImageReadAccessor.h>
#include <mitkLabel.h>

#include <itkBinaryDilateImageFilter.h>
#include <itkFlatStructuringElement.h>
#include <itkImageRegionConstIterator.h>
#include <itkImageRegionIterator.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace
{
  /** Prefix sums over (g = bin index, h = count) for O(1) segment fit errors. */
  class SegmentSums
  {
  public:
    explicit SegmentSums(const std::vector<double>& histogram)
      : m_H(histogram.size() + 1, 0.0), m_HH(m_H), m_G(m_H), m_GG(m_H), m_GH(m_H)
    {
      for (std::size_t i = 0; i < histogram.size(); ++i)
      {
        const auto g = static_cast<double>(i);
        const auto h = histogram[i];
        m_H[i + 1] = m_H[i] + h;
        m_HH[i + 1] = m_HH[i] + h * h;
        m_G[i + 1] = m_G[i] + g;
        m_GG[i + 1] = m_GG[i] + g * g;
        m_GH[i + 1] = m_GH[i] + g * h;
      }
    }

    /** Fit error of the bins [first, last]; needs at least two bins. */
    double Error(std::size_t first, std::size_t last, mitk::TPointSegmentationFilter::FitError fitError) const
    {
      const auto n = static_cast<double>(last - first + 1);
      const auto sum = [first, last](const std::vector<double>& prefix) { return prefix[last + 1] - prefix[first]; };
      const double sh = sum(m_H);
      const double shh = sum(m_HH);
      const double sg = sum(m_G);
      const double sgg = sum(m_GG);
      const double sgh = sum(m_GH);

      // PlaquePicker subtracts Sh/n where the least-squares residual has Sh^2/n; both are kept
      // so that masks can be reproduced exactly or computed with the textbook criterion.
      const double meanTerm = fitError == mitk::TPointSegmentationFilter::FitError::PlaquePicker ? sh / n : sh * sh / n;
      const double covariance = n * sgh - sg * sh;
      return shh - meanTerm - covariance * covariance / (n * (n * sgg - sg * sg));
    }

  private:
    std::vector<double> m_H, m_HH, m_G, m_GG, m_GH;
  };

  /** In-plane cross of radius 1; repeated dilation with it grows a diamond like a city-block distance. */
  template <unsigned int VImageDimension>
  itk::FlatStructuringElement<VImageDimension> CreateInPlaneCross()
  {
    typename itk::FlatStructuringElement<VImageDimension>::RadiusType radius;
    radius.Fill(0);
    radius[0] = 1;
    radius[1] = 1;
    return itk::FlatStructuringElement<VImageDimension>::Cross(radius);
  }
}

void mitk::TPointSegmentationFilter::SetRegionMask(const Image* mask)
{
  if (m_RegionMask != mask)
  {
    m_RegionMask = mask;
    this->Modified();
  }
}

std::optional<std::size_t> mitk::TPointSegmentationFilter::ComputeThresholdBin(const std::vector<double>& histogram, FitError fitError)
{
  if (std::none_of(histogram.cbegin(), histogram.cend(), [](double count) { return count > 0.0; }))
    mitkThrow() << "T-point thresholding needs a non-empty histogram.";

  const std::size_t peak = std::max_element(histogram.cbegin(), histogram.cend()) - histogram.cbegin();
  const std::size_t last = histogram.size() - 1;
  if (last - peak < 1)
    mitkThrow() << "T-point thresholding needs at least two histogram bins from the peak to the brightest bin, but the peak is the last bin.";

  const SegmentSums sums(histogram);

  // A split k fits [peak, k] and [k + 1, last] separately; each needs two bins for a line.
  // k = last means one line over the whole tail, as PlaquePicker also considers it.
  std::optional<std::size_t> bestSplit;
  double bestError = std::numeric_limits<double>::infinity();
  const auto consider = [&](std::size_t split, double error)
  {
    if (error < bestError)
    {
      bestError = error;
      bestSplit = split;
    }
  };

  for (std::size_t split = peak + 1; split + 2 <= last; ++split)
    consider(split, sums.Error(peak, split, fitError) + sums.Error(split + 1, last, fitError));
  consider(last, sums.Error(peak, last, fitError));

  if (!bestSplit.has_value() || *bestSplit == last)
    return std::nullopt;

  return *bestSplit + 1;
}

template <typename TPixel, unsigned int VImageDimension>
void mitk::TPointSegmentationFilter::Apply(const itk::Image<TPixel, VImageDimension>* input)
{
  using InputImageType = itk::Image<TPixel, VImageDimension>;
  using OutputImageType = itk::Image<Label::PixelType, VImageDimension>;

  const auto region = input->GetLargestPossibleRegion();
  const auto numberOfPixels = region.GetNumberOfPixels();

  // The region mask is read in buffer order, which is the iteration order of the largest region.
  std::optional<ImageReadAccessor> maskAccessor;
  const Label::PixelType* maskBuffer = nullptr;
  if (m_RegionMask.IsNotNull())
  {
    if (m_RegionMask->GetPixelType() != MakeScalarPixelType<Label::PixelType>())
      mitkThrow() << "T-point region mask must have the pixel type of mitk::Label.";

    std::size_t maskPixels = 1;
    for (unsigned int i = 0; i < m_RegionMask->GetDimension() && i < 3; ++i)
      maskPixels *= m_RegionMask->GetDimension(i);
    if (maskPixels != numberOfPixels)
      mitkThrow() << "T-point region mask has " << maskPixels << " pixels, but the image has " << numberOfPixels << ".";

    maskAccessor.emplace(m_RegionMask, m_RegionMask->GetVolumeData(0));
    maskBuffer = static_cast<const Label::PixelType*>(maskAccessor->GetData());
  }

  const auto isInRegion = [maskBuffer](std::size_t index, double value)
  {
    return std::isfinite(value) && (nullptr == maskBuffer || 0 != maskBuffer[index]);
  };

  itk::ImageRegionConstIterator<InputImageType> inputIt(input, region);

  double minValue = std::numeric_limits<double>::max();
  double maxValue = std::numeric_limits<double>::lowest();
  m_NumberOfRegionPixels = 0;
  std::size_t index = 0;
  for (inputIt.GoToBegin(); !inputIt.IsAtEnd(); ++inputIt, ++index)
  {
    const auto value = static_cast<double>(inputIt.Get());
    if (isInRegion(index, value))
    {
      ++m_NumberOfRegionPixels;
      if (0.0 != value)
      {
        minValue = std::min(minValue, value);
        maxValue = std::max(maxValue, value);
      }
    }
  }

  if (!(minValue < maxValue))
    mitkThrow() << "T-point thresholding needs at least two distinct non-zero intensities inside the region.";

  // Integer intensities are spread over [min, max + 1) so that every bin covers whole
  // intensity steps; more bins than steps would leave empty bins that distort the fit.
  auto numberOfBins = m_NumberOfBins;
  double upperBound = maxValue;
  if constexpr (std::is_integral_v<TPixel>)
  {
    upperBound = maxValue + 1.0;
    numberOfBins = static_cast<unsigned int>(std::min<double>(numberOfBins, upperBound - minValue));
  }

  const double binWidth = (upperBound - minValue) / numberOfBins;
  std::vector<double> histogram(numberOfBins, 0.0);
  index = 0;
  for (inputIt.GoToBegin(); !inputIt.IsAtEnd(); ++inputIt, ++index)
  {
    const auto value = static_cast<double>(inputIt.Get());
    if (isInRegion(index, value) && 0.0 != value)
    {
      const auto bin = static_cast<std::size_t>((value - minValue) / binWidth);
      histogram[std::min<std::size_t>(bin, numberOfBins - 1)] += 1.0;
    }
  }

  const auto thresholdBin = ComputeThresholdBin(histogram, m_FitErrorMeasure);
  m_ThresholdFound = thresholdBin.has_value();
  m_Threshold = m_ThresholdFound ? minValue + (*thresholdBin + 0.5) * binWidth : maxValue;

  auto labelImage = OutputImageType::New();
  labelImage->CopyInformation(input);
  labelImage->SetRegions(region);
  labelImage->Allocate();

  itk::ImageRegionIterator<OutputImageType> outputIt(labelImage, region);
  index = 0;
  for (inputIt.GoToBegin(), outputIt.GoToBegin(); !inputIt.IsAtEnd(); ++inputIt, ++outputIt, ++index)
  {
    const auto value = static_cast<double>(inputIt.Get());
    outputIt.Set(isInRegion(index, value) && value > m_Threshold ? 1 : 0);
  }

  if (m_DilationRadius > 0)
  {
    using DilateFilterType = itk::BinaryDilateImageFilter<OutputImageType, OutputImageType, itk::FlatStructuringElement<VImageDimension>>;
    for (unsigned int step = 0; step < m_DilationRadius; ++step)
    {
      auto dilateFilter = DilateFilterType::New();
      dilateFilter->SetInput(labelImage);
      dilateFilter->SetKernel(CreateInPlaneCross<VImageDimension>());
      dilateFilter->SetForegroundValue(1);
      dilateFilter->SetBackgroundValue(0);
      dilateFilter->Update();
      labelImage = dilateFilter->GetOutput();
      labelImage->DisconnectPipeline();
    }
  }

  // Dilation may reach outside the region; those pixels are dropped, the rest of the region becomes background.
  outputIt = itk::ImageRegionIterator<OutputImageType>(labelImage, region);
  m_NumberOfMaskPixels = 0;
  index = 0;
  for (inputIt.GoToBegin(), outputIt.GoToBegin(); !inputIt.IsAtEnd(); ++inputIt, ++outputIt, ++index)
  {
    if (!isInRegion(index, static_cast<double>(inputIt.Get())))
      outputIt.Set(0);
    else if (1 == outputIt.Get())
      ++m_NumberOfMaskPixels;
    else if (m_CreateBackground)
      outputIt.Set(2);
  }

  Image::Pointer output = this->GetOutput();
  CastToMitkImage(labelImage.GetPointer(), output);
}

void mitk::TPointSegmentationFilter::GenerateData()
{
  if (m_NumberOfBins < 4)
    mitkThrow() << "T-point thresholding needs at least 4 histogram bins, but got " << m_NumberOfBins << ".";

  AccessByItk(this->GetInput(), Apply);
}
