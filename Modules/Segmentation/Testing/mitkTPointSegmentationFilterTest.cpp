/*============================================================================

The Medical Imaging Interaction Toolkit (MITK)

Copyright (c) German Cancer Research Center (DKFZ)
All rights reserved.

Use of this source code is governed by a 3-clause BSD license that can be
found in the LICENSE file.

============================================================================*/

#include <mitkTPointSegmentationFilter.h>

#include <mitkException.h>
#include <mitkITKImageImport.h>
#include <mitkImageToItk.h>
#include <mitkLabel.h>
#include <mitkTestFixture.h>
#include <mitkTestingMacros.h>

#include <itkImage.h>
#include <itkImageRegionConstIterator.h>
#include <itkImageRegionIterator.h>

#include <numeric>

namespace
{
  using FitError = mitk::TPointSegmentationFilter::FitError;
  using ItkImageType = itk::Image<float, 3>;
  using LabelImageType = itk::Image<mitk::Label::PixelType, 3>;

  /**
   * Steep segment y = 100 - 20x for x in [0, 4] and flat segment y = 15 - x for x in [5, 11]:
   * the least-squares fit splits after bin 4. PlaquePicker's error term Sh/n penalizes even
   * perfect fits by Sh(Sh-1)/n, so it prefers one line over the whole tail here.
   */
  const std::vector<double> TwoSegmentTail = { 100, 80, 60, 40, 20, 10, 9, 8, 7, 6, 5, 4 };

  /**
   * Log-normal background (5000 pixels) plus a brighter log-normal population (150 pixels),
   * binned into 40 bins. The expected threshold bins were computed with PlaquePicker::tpoint
   * in R, passing the same equal-width bin edges.
   */
  const std::vector<double> PlaqueLikeHistogram1 = { 278, 1744, 1564, 780, 375, 141, 67, 43, 27, 10, 6, 16, 13, 12,
    16, 10, 8, 7, 3, 4, 3, 2, 3, 4, 3, 4, 0, 0, 0, 1, 1, 2, 0, 0, 1, 0, 0, 0, 0, 2 };
  const std::vector<double> PlaqueLikeHistogram2 = { 97, 1206, 1511, 1027, 559, 286, 145, 94, 42, 30, 12, 12, 15, 5,
    12, 7, 10, 9, 5, 13, 7, 5, 4, 5, 2, 0, 2, 7, 4, 1, 3, 4, 2, 2, 1, 1, 0, 1, 1, 1 };
  const std::vector<double> PlaqueLikeHistogram3 = { 374, 1964, 1511, 692, 237, 139, 53, 34, 19, 11, 15, 10, 11, 15,
    6, 6, 9, 8, 2, 6, 3, 2, 2, 3, 3, 2, 2, 2, 5, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 1 };

  /** Threshold bin, or -1 if none was found; printable in assertion messages, unlike std::optional. */
  long ThresholdBin(const std::vector<double>& histogram, FitError fitError)
  {
    const auto bin = mitk::TPointSegmentationFilter::ComputeThresholdBin(histogram, fitError);
    return bin.has_value() ? static_cast<long>(*bin) : -1;
  }

  /** Hands the buffer to the MITK image; ImportItkImage would reference the buffer of a temporary. */
  template <typename TImage>
  mitk::Image::Pointer ToMitk(itk::SmartPointer<TImage> image)
  {
    return mitk::GrabItkImageMemory(image);
  }

  ItkImageType::Pointer CreateImage(unsigned int sizeX, unsigned int sizeY, float value)
  {
    ItkImageType::SizeType size = { { sizeX, sizeY, 1 } };
    auto image = ItkImageType::New();
    image->SetRegions(ItkImageType::RegionType(size));
    image->Allocate();
    image->FillBuffer(value);
    return image;
  }

  /** Writes TwoSegmentTail as intensities: value v + 1 occurs TwoSegmentTail[v] times, row by row. */
  ItkImageType::Pointer CreateTwoSegmentImage()
  {
    const auto numberOfPixels = static_cast<unsigned int>(std::accumulate(TwoSegmentTail.cbegin(), TwoSegmentTail.cend(), 0.0));
    auto image = CreateImage(numberOfPixels, 1, 0.0f);
    ItkImageType::IndexType index = { { 0, 0, 0 } };
    for (std::size_t value = 0; value < TwoSegmentTail.size(); ++value)
    {
      for (int i = 0; i < static_cast<int>(TwoSegmentTail[value]); ++i, ++index[0])
        image->SetPixel(index, static_cast<float>(value + 1));
    }
    return image;
  }

  LabelImageType::Pointer GetLabelImage(const mitk::Image* image)
  {
    auto result = LabelImageType::New();
    result->Graft(mitk::ImageToItkImage<mitk::Label::PixelType, 3>(image));
    return result;
  }

  std::vector<unsigned int> CountLabels(const mitk::Image* labelImage)
  {
    const auto image = GetLabelImage(labelImage);
    std::vector<unsigned int> counts(3, 0);
    itk::ImageRegionConstIterator<LabelImageType> it(image, image->GetLargestPossibleRegion());
    for (it.GoToBegin(); !it.IsAtEnd(); ++it)
      ++counts.at(it.Get());
    return counts;
  }
}

class mitkTPointSegmentationFilterTestSuite : public mitk::TestFixture
{
  CPPUNIT_TEST_SUITE(mitkTPointSegmentationFilterTestSuite);
  MITK_TEST(ComputeThresholdBin_PlaquePicker_MatchesRReference);
  MITK_TEST(ComputeThresholdBin_PlaquePickerOnTwoExactLines_FindsNoThreshold);
  MITK_TEST(ComputeThresholdBin_LeastSquaresOnTwoExactLines_SplitsBetweenThem);
  MITK_TEST(ComputeThresholdBin_PlaquePickerOnSingleLine_FindsNoThreshold);
  MITK_TEST(ComputeThresholdBin_PeakIsLastBin_Throws);
  MITK_TEST(ComputeThresholdBin_EmptyHistogram_Throws);
  MITK_TEST(Update_ZeroPixels_AreExcludedFromHistogram);
  MITK_TEST(Update_RegionMask_RestrictsMaskAndBackground);
  MITK_TEST(Update_Dilation_GrowsDiamondInPlane);
  MITK_TEST(Update_NoThreshold_ProducesEmptyMask);
  MITK_TEST(Update_ConstantImage_Throws);
  CPPUNIT_TEST_SUITE_END();

public:
  void ComputeThresholdBin_PlaquePicker_MatchesRReference()
  {
    CPPUNIT_ASSERT_EQUAL(11L, ThresholdBin(PlaqueLikeHistogram1, FitError::PlaquePicker));
    CPPUNIT_ASSERT_EQUAL(12L, ThresholdBin(PlaqueLikeHistogram2, FitError::PlaquePicker));
    CPPUNIT_ASSERT_EQUAL(10L, ThresholdBin(PlaqueLikeHistogram3, FitError::PlaquePicker));
  }

  void ComputeThresholdBin_PlaquePickerOnTwoExactLines_FindsNoThreshold()
  {
    CPPUNIT_ASSERT_EQUAL(-1L, ThresholdBin(TwoSegmentTail, FitError::PlaquePicker));
  }

  void ComputeThresholdBin_LeastSquaresOnTwoExactLines_SplitsBetweenThem()
  {
    CPPUNIT_ASSERT_EQUAL(5L, ThresholdBin(TwoSegmentTail, FitError::LeastSquares));

    std::vector<double> withLeadingBins = { 3, 30, 70 };
    withLeadingBins.insert(withLeadingBins.end(), TwoSegmentTail.cbegin(), TwoSegmentTail.cend());
    CPPUNIT_ASSERT_EQUAL(8L, ThresholdBin(withLeadingBins, FitError::LeastSquares));
  }

  void ComputeThresholdBin_PlaquePickerOnSingleLine_FindsNoThreshold()
  {
    const std::vector<double> histogram = { 50, 40, 30, 20, 10 };
    CPPUNIT_ASSERT_EQUAL(-1L, ThresholdBin(histogram, FitError::PlaquePicker));
  }

  void ComputeThresholdBin_PeakIsLastBin_Throws()
  {
    const std::vector<double> histogram = { 1, 2, 3, 4 };
    CPPUNIT_ASSERT_THROW(mitk::TPointSegmentationFilter::ComputeThresholdBin(histogram, FitError::PlaquePicker), mitk::Exception);
  }

  void ComputeThresholdBin_EmptyHistogram_Throws()
  {
    const std::vector<double> histogram(10, 0.0);
    CPPUNIT_ASSERT_THROW(mitk::TPointSegmentationFilter::ComputeThresholdBin(histogram, FitError::PlaquePicker), mitk::Exception);
  }

  void Update_ZeroPixels_AreExcludedFromHistogram()
  {
    // Intensities 1..12 span 12 bins of width 11/12; the least-squares split puts the
    // threshold at the center of bin 5: 1 + 5.5 * 11 / 12. Without excluding the many
    // zero pixels, the peak would be at zero and the threshold elsewhere.
    auto image = CreateTwoSegmentImage();
    auto padded = CreateImage(image->GetLargestPossibleRegion().GetSize(0), 20, 0.0f);
    itk::ImageRegionConstIterator<ItkImageType> source(image, image->GetLargestPossibleRegion());
    itk::ImageRegionIterator<ItkImageType> target(padded, image->GetLargestPossibleRegion());
    for (source.GoToBegin(), target.GoToBegin(); !source.IsAtEnd(); ++source, ++target)
      target.Set(source.Get());

    auto filter = mitk::TPointSegmentationFilter::New();
    filter->SetNumberOfBins(12);
    filter->SetFitErrorMeasure(FitError::LeastSquares);
    filter->SetInput(ToMitk(padded));
    filter->Update();

    CPPUNIT_ASSERT(filter->GetThresholdFound());
    CPPUNIT_ASSERT_DOUBLES_EQUAL(1.0 + 5.5 * 11.0 / 12.0, filter->GetThreshold(), 1e-9);
    // Intensities 7..12 lie above the threshold of about 6.04.
    CPPUNIT_ASSERT_EQUAL(39u, CountLabels(filter->GetOutput())[1]);
  }

  void Update_RegionMask_RestrictsMaskAndBackground()
  {
    // Left half: the two-segment intensities; right half: bright pixels outside the region.
    auto values = CreateTwoSegmentImage();
    const auto width = static_cast<unsigned int>(values->GetLargestPossibleRegion().GetSize(0));
    auto image = CreateImage(2 * width, 1, 1000.0f);
    itk::ImageRegionConstIterator<ItkImageType> source(values, values->GetLargestPossibleRegion());
    itk::ImageRegionIterator<ItkImageType> target(image, values->GetLargestPossibleRegion());
    for (source.GoToBegin(), target.GoToBegin(); !source.IsAtEnd(); ++source, ++target)
      target.Set(source.Get());

    LabelImageType::SizeType size = { { 2 * width, 1, 1 } };
    auto mask = LabelImageType::New();
    mask->SetRegions(LabelImageType::RegionType(size));
    mask->Allocate();
    mask->FillBuffer(0);
    LabelImageType::RegionType regionPart(size);
    regionPart.SetSize(0, width);
    for (itk::ImageRegionIterator<LabelImageType> it(mask, regionPart); !it.IsAtEnd(); ++it)
      it.Set(5);

    auto filter = mitk::TPointSegmentationFilter::New();
    filter->SetNumberOfBins(12);
    filter->SetFitErrorMeasure(FitError::LeastSquares);
    filter->SetCreateBackground(true);
    filter->SetRegionMask(ToMitk(mask));
    filter->SetInput(ToMitk(image));
    filter->Update();

    CPPUNIT_ASSERT_DOUBLES_EQUAL(1.0 + 5.5 * 11.0 / 12.0, filter->GetThreshold(), 1e-9);
    CPPUNIT_ASSERT_EQUAL(std::size_t(width), filter->GetNumberOfRegionPixels());
    CPPUNIT_ASSERT_EQUAL(std::size_t(39), filter->GetNumberOfMaskPixels());

    const auto counts = CountLabels(filter->GetOutput());
    CPPUNIT_ASSERT_EQUAL(width, counts[0]);
    CPPUNIT_ASSERT_EQUAL(39u, counts[1]);
    CPPUNIT_ASSERT_EQUAL(width - 39u, counts[2]);
  }

  void Update_Dilation_GrowsDiamondInPlane()
  {
    // Zero background with the two-segment intensities: the 310 dim ones (1..6) in rows 40..43,
    // the 39 bright ones (7..12) isolated on a grid with spacing 5, so their dilations never touch.
    auto image = CreateImage(100, 100, 0.0f);
    unsigned int dim = 0;
    unsigned int bright = 0;
    for (std::size_t value = 0; value < TwoSegmentTail.size(); ++value)
    {
      for (int i = 0; i < static_cast<int>(TwoSegmentTail[value]); ++i)
      {
        ItkImageType::IndexType index = { { 0, 0, 0 } };
        if (value < 6)
        {
          index[0] = dim % 100;
          index[1] = 40 + dim / 100;
          ++dim;
        }
        else
        {
          index[0] = 5 + 5 * (bright % 13);
          index[1] = 5 + 5 * (bright / 13);
          ++bright;
        }
        image->SetPixel(index, static_cast<float>(value + 1));
      }
    }

    auto filter = mitk::TPointSegmentationFilter::New();
    filter->SetNumberOfBins(12);
    filter->SetFitErrorMeasure(FitError::LeastSquares);
    filter->SetInput(ToMitk(image));
    filter->Update();
    CPPUNIT_ASSERT_EQUAL(std::size_t(39), filter->GetNumberOfMaskPixels());

    filter->SetDilationRadius(1);
    filter->Update();
    CPPUNIT_ASSERT_EQUAL(std::size_t(39 * 5), filter->GetNumberOfMaskPixels());

    filter->SetDilationRadius(2);
    filter->Update();
    CPPUNIT_ASSERT_EQUAL(std::size_t(39 * 13), filter->GetNumberOfMaskPixels());

    // Diamond, not square: around (5, 5), city-block distance 2 is inside; (7, 6) and the
    // square's corner (7, 7) are outside and at least 4 away from the neighboring grid pixels.
    const auto labels = GetLabelImage(filter->GetOutput());
    CPPUNIT_ASSERT_EQUAL(mitk::Label::PixelType(1), labels->GetPixel({ { 7, 5, 0 } }));
    CPPUNIT_ASSERT_EQUAL(mitk::Label::PixelType(1), labels->GetPixel({ { 6, 6, 0 } }));
    CPPUNIT_ASSERT_EQUAL(mitk::Label::PixelType(0), labels->GetPixel({ { 7, 6, 0 } }));
    CPPUNIT_ASSERT_EQUAL(mitk::Label::PixelType(0), labels->GetPixel({ { 7, 7, 0 } }));
  }

  void Update_NoThreshold_ProducesEmptyMask()
  {
    auto filter = mitk::TPointSegmentationFilter::New();
    filter->SetNumberOfBins(12);
    filter->SetFitErrorMeasure(FitError::PlaquePicker);
    filter->SetCreateBackground(true);
    filter->SetInput(ToMitk(CreateTwoSegmentImage()));
    filter->Update();

    CPPUNIT_ASSERT(!filter->GetThresholdFound());
    CPPUNIT_ASSERT_DOUBLES_EQUAL(12.0, filter->GetThreshold(), 1e-9);
    const auto counts = CountLabels(filter->GetOutput());
    CPPUNIT_ASSERT_EQUAL(0u, counts[1]);
    CPPUNIT_ASSERT_EQUAL(349u, counts[2]);
  }

  void Update_ConstantImage_Throws()
  {
    auto filter = mitk::TPointSegmentationFilter::New();
    filter->SetInput(ToMitk(CreateImage(10, 10, 7.0f)));
    CPPUNIT_ASSERT_THROW(filter->Update(), mitk::Exception);
  }
};

MITK_TEST_SUITE_REGISTRATION(mitkTPointSegmentationFilter)
