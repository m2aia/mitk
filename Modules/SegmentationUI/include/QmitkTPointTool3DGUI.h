/*============================================================================

The Medical Imaging Interaction Toolkit (MITK)

Copyright (c) German Cancer Research Center (DKFZ)
All rights reserved.

Use of this source code is governed by a 3-clause BSD license that can be
found in the LICENSE file.

============================================================================*/

#ifndef QmitkTPointTool3DGUI_h
#define QmitkTPointTool3DGUI_h

#include <QmitkMultiLabelSegWithPreviewToolGUIBase.h>

#include <mitkITKEventObserverGuard.h>

#include <MitkSegmentationUIExports.h>
#include <memory>

namespace Ui
{
  class QmitkTPointToolWidgetControls;
}

/**
  \brief GUI for mitk::TPointTool3D: region restriction, histogram and fit settings, mask
  post-processing, preview, and a report of the computed threshold and mask size.

  \sa mitk::TPointTool3D
  \sa QmitkMultiLabelSegWithPreviewToolGUIBase
*/
class MITKSEGMENTATIONUI_EXPORT QmitkTPointTool3DGUI : public QmitkMultiLabelSegWithPreviewToolGUIBase
{
  Q_OBJECT

public:
  mitkClassMacro(QmitkTPointTool3DGUI, QmitkMultiLabelSegWithPreviewToolGUIBase);
  itkFactorylessNewMacro(Self);
  itkCloneMacro(Self);

protected slots:
  void OnPreviewBtnClicked();

protected:
  QmitkTPointTool3DGUI();
  ~QmitkTPointTool3DGUI() override;

  void ConnectNewTool(mitk::SegWithPreviewTool* newTool) override;
  void InitializeUI(QBoxLayout* mainLayout) override;

  void EnableWidgets(bool enabled) override;

private:
  /** Fills the region combo box with the labels of the working segmentation, keeping the selection if possible. */
  void UpdateRegionList();
  void UpdateResultLabel();

  std::unique_ptr<Ui::QmitkTPointToolWidgetControls> m_Controls;

  bool m_FirstPreviewComputation = true;
  EnableConfirmSegBtnFunctionType m_SuperclassEnableConfirmSegBtnFnc;

  mitk::ITKEventObserverGuard m_LabelObserver;
};

#endif
