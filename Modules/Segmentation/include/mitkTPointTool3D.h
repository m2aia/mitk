/*============================================================================

The Medical Imaging Interaction Toolkit (MITK)

Copyright (c) German Cancer Research Center (DKFZ)
All rights reserved.

Use of this source code is governed by a 3-clause BSD license that can be
found in the LICENSE file.

============================================================================*/

#ifndef mitkTPointTool3D_h
#define mitkTPointTool3D_h

#include <mitkSegWithPreviewTool.h>
#include <mitkTPointSegmentationFilter.h>
#include <MitkSegmentationExports.h>

#include <optional>

namespace us
{
  class ModuleResource;
}

namespace mitk
{
  class Image;

  /**
   * \brief T-point threshold 3D segmentation tool with preview, producing a binary mask.
   *
   * Masks the bright pixels of the reference image at the threshold found by the T-point
   * method, which is suited to images with a unimodal histogram (a large homogeneous
   * background and a small bright foreground, e.g. amyloid plaques in an ion image), where
   * Otsu's method tends to fail. The analysis can be restricted to a label of the working
   * segmentation, the mask can be dilated, and the rest of the region can be added as a
   * background label.
   *
   * \ingroup ToolManagerEtAl
   * \sa TPointSegmentationFilter, OtsuTool3D, SegWithPreviewTool
   */
  class MITKSEGMENTATION_EXPORT TPointTool3D : public SegWithPreviewTool
  {
  public:
    mitkClassMacro(TPointTool3D, SegWithPreviewTool);
    itkFactorylessNewMacro(Self);
    itkCloneMacro(Self);

    using FitError = TPointSegmentationFilter::FitError;

    const char *GetName() const override;
    us::ModuleResource GetIconResource() const override;

    void Activated() override;

    itkSetMacro(NumberOfBins, unsigned int);
    itkGetConstMacro(NumberOfBins, unsigned int);

    itkSetEnumMacro(FitErrorMeasure, FitError);
    itkGetEnumMacro(FitErrorMeasure, FitError);

    itkSetMacro(DilationRadius, unsigned int);
    itkGetConstMacro(DilationRadius, unsigned int);

    itkSetMacro(CreateBackground, bool);
    itkGetConstMacro(CreateBackground, bool);

    /** \brief Label of the working segmentation the analysis is restricted to; nothing means the whole image. */
    void SetRegionLabel(std::optional<MultiLabelSegmentation::LabelValueType> label);
    std::optional<MultiLabelSegmentation::LabelValueType> GetRegionLabel() const;

    /** \brief Filter state of the most recently computed time step, for reporting the threshold and mask size. */
    const TPointSegmentationFilter* GetLastFilter() const;

  protected:
    TPointTool3D();
    ~TPointTool3D() override = default;

    void UpdatePrepare() override;
    void DoUpdatePreview(const Image* inputAtTimeStep, const Image* oldSegAtTimeStep, MultiLabelSegmentation* previewImage, TimeStepType timeStep) override;

  private:
    unsigned int m_NumberOfBins = 500;
    FitError m_FitErrorMeasure = FitError::PlaquePicker;
    unsigned int m_DilationRadius = 0;
    bool m_CreateBackground = false;
    std::optional<MultiLabelSegmentation::LabelValueType> m_RegionLabel;

    Image::Pointer m_RegionMask;
    TPointSegmentationFilter::Pointer m_LastFilter;
  };
}

#endif
